"""R38-only AMP/EMA correction; preserve R28 loss, accumulation and LR clock."""
from r11_deim_runtime import epoch_function as accumulating_epoch


def new_counters():
    return dict(boundary_attempts=0, optimizer_updates=0, amp_skips=0, ema_updates=0)


def validate_counters(counters, ema_updates, completed_epochs=None):
    if (set(counters) != set(new_counters()) or any(type(v) is not int or v < 0 for v in counters.values()) or
            counters['boundary_attempts'] != counters['optimizer_updates'] + counters['amp_skips'] or
            counters['ema_updates'] != counters['optimizer_updates'] or counters['ema_updates'] != ema_updates or
            (completed_epochs is not None and counters['boundary_attempts'] != completed_epochs * 88)):
        raise ValueError('R38 boundary/optimizer/skip/EMA counters differ')


def epoch_function(upstream):
    _, text = accumulating_epoch(upstream)
    patches = [
        ('    optimizer.zero_grad()\n    cur_iters',
         '    counters = kwargs.pop("counters", None)\n'
         '    if counters is None:\n        counters = new_counters()\n'
         '    optimizer.zero_grad()\n    cur_iters'),
        ('        boundary()\n', '        boundary()\n        step_applied = False\n'),
        ('                scaler.step(optimizer)\n                scaler.update()',
         '                scale_before = scaler.get_scale()\n                scaler.step(optimizer)\n'
         '                scaler.update()\n                step_applied = scaler.get_scale() >= scale_before'),
        ('                optimizer.step()\n', '                optimizer.step()\n                step_applied = True\n'),
        ('        if ema is not None and do_step:\n            ema.update(model)',
         '        if do_step:\n            counters["boundary_attempts"] += 1\n'
         '            counters["optimizer_updates"] += int(step_applied)\n'
         '            counters["amp_skips"] += int(not step_applied)\n'
         '        if ema is not None and step_applied:\n            ema.update(model)\n'
         '            counters["ema_updates"] += 1'),
    ]
    for old, new in patches:
        if text.count(old) != 1:
            raise ValueError('Pinned R38 lifecycle site differs: ' + old)
        text = text.replace(old, new)
    namespace = dict(upstream.__dict__, new_counters=new_counters)
    exec(compile(text, '<r38-amp-ema-epoch>', 'exec'), namespace)
    return namespace['train_one_epoch'], text
