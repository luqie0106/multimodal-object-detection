"""Bounded R28 batch policy and epoch-boundary scheduler migration; no runtime side effects."""
from copy import deepcopy
from math import ceil


def compatible_recipe(old, new):
    return (old.get('batch_size'), old.get('accumulate')) in ((1, 16), (2, 8)) and (
        new.get('batch_size'), new.get('accumulate')) in ((1, 16), (2, 8)) and {
        k: v for k, v in old.items() if k not in ('batch_size', 'accumulate')
    } == {k: v for k, v in new.items() if k not in ('batch_size', 'accumulate')}


def canonical_iteration(current, batch, images=1400):
    """Preserve the admitted b1 LR at every optimizer boundary (scheduler runs after batch).

    At b2 boundary i=7 the applied LR is from prior i=6: canonical14, exactly
    b1 boundary i=15's prior14. Clamp epoch-end to1399 so saved LR also agrees.
    """
    epoch, within = divmod(current, images // batch)
    return epoch * images + min((within + 1) * batch if batch == 2 else within, images - 1)


def migrate_schedule(state, old, new):
    if not compatible_recipe(old, new):
        raise ValueError('Only the authorized b2a8/b1a16 recipe pair may migrate')
    epochs = state['last_epoch'] + 1
    before, after = 1400 // old['batch_size'], 1400 // new['batch_size']
    scheduler = deepcopy(state['lr_scheduler'])
    if scheduler['last_iter'] != epochs * before - 1:
        raise ValueError('Batch migration requires a durable complete epoch')
    if state['ema']['updates'] != epochs * ceil(before / old['accumulate']):
        raise ValueError('EMA update boundary contract differs')
    expected = {'iter_per_epoch': before, 'warmup_iter': old['warmup_epochs'] * before}
    if any(scheduler['spec'][k] != v for k, v in expected.items()):
        raise ValueError('Unexpected original scheduler units')
    scheduler['spec'].update(iter_per_epoch=after, warmup_iter=new['warmup_epochs'] * after)
    scheduler['last_iter'] = epochs * after - 1
    # Optimizer groups/LRs/moments/step, scaler and RNG are not altered.
    state['lr_scheduler'] = scheduler
    return {'epoch': epochs, 'old_batch': old['batch_size'], 'new_batch': new['batch_size'],
            'old_last_iter': epochs * before - 1, 'new_last_iter': scheduler['last_iter'],
            'canonical_last_iter': epochs * 1400 - 1,
            'optimizer_steps': max(float(v['step']) for v in state['optimizer']['state'].values()),
            'ema_updates': state['ema']['updates'],
            'lrs': [g['lr'] for g in state['optimizer']['param_groups']]}


def oom_action(state, failure, checkpoint_epoch):
    """Called only after an explicitly typed CUDA OOM and full child cleanup."""
    state = deepcopy(state)
    prior = state.get('last_failure')
    batch = state['batch']
    if batch == 2:
        state['b2_ooms'] = state.get('b2_ooms', 0) + 1
        stalled = (prior is not None and prior['checkpoint_epoch'] == checkpoint_epoch and
                   failure['completed_images'] <= prior['completed_images'])
        state['stalled_recoveries'] = state.get('stalled_recoveries', 0) + 1 if stalled else 0
        if state['b2_ooms'] >= 3 or state['stalled_recoveries'] >= 2:
            state.update(batch=1, permanently_b1=True, b1_ooms=0)
            action = 'fallback_b1'
        else:
            action = 'retry_b2'
    else:
        state['b1_ooms'] = state.get('b1_ooms', 0) + 1
        action = 'retry_b1' if state['b1_ooms'] == 1 else 'stop'
    state['last_failure'] = {'checkpoint_epoch': checkpoint_epoch,
                             'completed_images': failure['completed_images']}
    return state, action
