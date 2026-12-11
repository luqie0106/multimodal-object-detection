"""RF-DETR 1.12.1: EMA follows successful native AdamW updates under FP16."""
import json
import os
from pathlib import Path
import torch
from rfdetr.training.callbacks.ema import RFDETREMACallback


class SuccessfulEMA(RFDETREMACallback):
    """Keep native EMA math/swaps/checkpointing; count real optimizer executions."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.successful_updates = 0

    def on_fit_start(self, trainer, pl_module):
        super().on_fit_start(trainer, pl_module)
        optimizer = trainer.optimizers[0]
        # Native RF FP16 uses non-fused AdamW, so GradScaler does not call step
        # at all on overflow. Fused AdamW has different post-hook semantics.
        if optimizer.defaults.get('fused') or getattr(optimizer, '_fuses_ema', False):
            raise RuntimeError('This FP16 success hook requires native non-fused AdamW')
        self._success_hook = optimizer.register_step_post_hook(self._updated)

    def _updated(self, optimizer, args, kwargs):
        self.successful_updates += 1

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        self._update_ema_for_step(pl_module, self.successful_updates)

    def state_dict(self):
        return {**super().state_dict(), 'successful_updates': self.successful_updates}

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        self.successful_updates = state_dict['successful_updates']

    def teardown(self, trainer, pl_module, stage):
        if hasattr(self, '_success_hook'):
            self._success_hook.remove()


def counters(trainer, ema):
    return dict(accumulation_boundaries=trainer.global_step,
                successful_optimizer_updates=ema.successful_updates,
                amp_skips=trainer.global_step-ema.successful_updates,
                ema_updates=int(ema._average_model.n_averaged.item()))


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


from pytorch_lightning import Callback


class Evidence(Callback):
    def __init__(self, run, recipe, admission=False, restored=None):
        self.run, self.recipe = Path(run), recipe
        self.admission, self.restored = admission, restored
        self.injected = False
        self.epoch_loss = 0.
        self.batches = 0

    def on_train_start(self, trainer, module):
        self.ema = next(c for c in trainer.callbacks if isinstance(c, SuccessfulEMA))
        groups = trainer.optimizers[0].param_groups
        write(self.run/'parameter_groups.json', [dict(initial_lr=g['initial_lr'],
              weight_decay=g['weight_decay'], parameters=sum(p.numel() for p in g['params'])) for g in groups])
        if self.restored:
            ck = torch.load(self.restored, map_location='cpu', weights_only=False)
            old = ck['rf_counts']
            if counters(trainer, self.ema) != old:
                raise RuntimeError('Restored update/EMA counters differ')
            if trainer.precision_plugin.scaler.state_dict() != ck['MixedPrecision']:
                raise RuntimeError('Restored GradScaler differs')
            if trainer.lr_scheduler_configs[0].scheduler.state_dict() != ck['lr_schedulers'][0]:
                raise RuntimeError('Restored scheduler differs')
            # Native Lightning restores live model and AdamW; check their actual
            # state here only in the short admission, not every formal resume.
            if self.admission:
                actual = trainer.optimizers[0].state_dict()
                for key, state in ck['optimizer_states'][0]['state'].items():
                    for name in ('step', 'exp_avg', 'exp_avg_sq'):
                        if not torch.equal(actual['state'][key][name].cpu(), state[name].cpu()):
                            raise RuntimeError('AdamW restoration differs')
                for key, val in ck['state_dict'].items():
                    if isinstance(val, torch.Tensor) and not torch.equal(module.state_dict()[key].cpu(), val):
                        raise RuntimeError('Live model restoration differs')
                saved = next(v['average_model_state_dict'] for v in ck['callbacks'].values()
                             if 'average_model_state_dict' in v)
                for key, val in self.ema._average_model.state_dict().items():
                    if isinstance(val, torch.Tensor) and not torch.equal(val.cpu(), saved[key]):
                        raise RuntimeError('EMA restoration differs')
            write(self.run/'restore.json', dict(passed=True, counts=old, scope='epoch-boundary'))
        self.start_success = self.ema.successful_updates

    def on_train_batch_start(self, trainer, module, batch, batch_idx):
        self.batch_idx = batch_idx
        if batch_idx == 0:
            samples, targets = batch
            write(self.run/'native_input.json', dict(shape=list(samples.tensors.shape),
                  mask_shape=list(samples.mask.shape), masked_pixels=int(samples.mask.sum()),
                  original_sizes=[t['orig_size'].tolist() for t in targets]))

    def on_after_backward(self, trainer, module):
        if (self.admission and not self.restored and not self.injected and
            self.ema.successful_updates >= 1 and (self.batch_idx+1) % 8 == 0):
            self.before_skip = counters(trainer, self.ema)
            self.ema_before = self.ema._average_model.n_averaged.item()
            for p in module.parameters():
                if p.grad is not None:
                    p.grad.fill_(float('inf'))
                    self.injected = True
                    break

    def on_before_backward(self, trainer, module, loss):
        if not torch.isfinite(loss).all():
            raise RuntimeError('Nonfinite training loss before backward/update')

    def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
        loss = outputs['loss'] if isinstance(outputs, dict) else outputs
        if loss is not None:
            self.epoch_loss += float(loss.detach()); self.batches += 1
        count = counters(trainer, self.ema)
        if self.injected and not hasattr(self, 'skip_verified'):
            if count['successful_optimizer_updates'] != self.before_skip['successful_optimizer_updates'] or self.ema._average_model.n_averaged.item() != self.ema_before:
                raise RuntimeError('Controlled AMP skip advanced AdamW or EMA')
            self.skip_verified = True
            write(self.run/'controlled_skip.json', dict(passed=True, before=self.before_skip, after=count))
        if self.admission:
            if self.restored and self.ema.successful_updates > self.start_success:
                trainer.should_stop = True
            elif self.injected and self.ema.successful_updates > self.before_skip['successful_optimizer_updates']:
                trainer.should_stop = True
            elif batch_idx >= 255:
                raise RuntimeError('Admission exceeded 256 microbatches without successful update/skip verification')

    def on_train_epoch_start(self, trainer, module):
        self.epoch_loss = 0.; self.batches = 0

    def on_train_epoch_end(self, trainer, module):
        count = counters(trainer, self.ema)
        if count['ema_updates'] != count['successful_optimizer_updates']:
            raise RuntimeError('EMA/successful update counts differ')
        record = dict(epoch=trainer.current_epoch+1, **count,
                      loss_lightning_accumulation_normalized=self.epoch_loss/max(self.batches,1),
                      scheduler_last_epoch=trainer.lr_scheduler_configs[0].scheduler.last_epoch,
                      learning_rates=[g['lr'] for g in trainer.optimizers[0].param_groups],
                      metrics={k:float(v) for k,v in trainer.callback_metrics.items() if getattr(v,'numel',lambda:1)()==1})
        with (self.run/'curve.jsonl').open('a') as f:
            f.write(json.dumps(record)+'\n')
        write(self.run/'progress.json', record)
        pause = os.environ.get('MMD_PAUSE_FILE')
        if pause and Path(pause).exists(): trainer.should_stop = True

    def on_save_checkpoint(self, trainer, module, checkpoint):
        checkpoint['rf_recipe'] = self.recipe
        checkpoint['rf_counts'] = counters(trainer, self.ema)

    def on_load_checkpoint(self, trainer, module, checkpoint):
        if checkpoint.get('rf_recipe') != self.recipe:
            raise RuntimeError('Resume must belong to this low-encoder-LR experiment')


def install(trainer):
    """Replace only the EMA callback class; inherit constructor/configuration."""
    for cb in trainer.callbacks:
        if isinstance(cb, RFDETREMACallback):
            cb.__class__ = SuccessfulEMA
            cb.successful_updates = 0
            return cb
    raise RuntimeError('Native EMA callback missing')
