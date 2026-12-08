"""Small Lightning callback for RF-DETR epoch interruption and full-state identity."""
from pathlib import Path
from time import perf_counter
import math

# Lightning 2.x stores precision state under the plugin class qualname.
# The installed-version lifecycle audit verifies this against the actual plugin.
SCALER_KEY = 'MixedPrecision'


def assert_precision(value, path='checkpoint'):
    import torch
    if isinstance(value, torch.Tensor):
        if value.is_floating_point():
            if value.dtype != torch.float32 or not torch.isfinite(value).all():
                raise ValueError(f'Nonfinite or non-FP32 resumable tensor: {path} {value.dtype}')
    elif isinstance(value, dict):
        for key, item in value.items(): assert_precision(item, f'{path}.{key}')
    elif isinstance(value, (list, tuple)):
        for i, item in enumerate(value): assert_precision(item, f'{path}[{i}]')
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError('Nonfinite resumable number: '+path)


def assert_control_state(value, path):
    """Framework counters/metrics need finite values, not model FP32 storage."""
    import torch
    if isinstance(value, torch.Tensor):
        if not torch.isfinite(value).all(): raise ValueError('Nonfinite control tensor: '+path)
    elif isinstance(value, dict):
        for key, item in value.items(): assert_control_state(item, f'{path}.{key}')
    elif isinstance(value, (list, tuple)):
        for i, item in enumerate(value): assert_control_state(item, f'{path}[{i}]')
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError('Nonfinite control number: '+path)


def validate_checkpoint(checkpoint):
    """Validate numerical training state separately from Lightning bookkeeping."""
    import torch
    for key in ('state_dict', 'optimizer_states', 'callbacks', 'lr_schedulers'):
        if not checkpoint.get(key): raise ValueError('Incomplete RF state: '+key)
    for key in ('state_dict', 'optimizer_states'):
        assert_precision(checkpoint[key], key)
    ema_count = 0
    for name, state in checkpoint['callbacks'].items():
        if 'average_model_state_dict' in state:
            ema_count += 1
            if not state['average_model_state_dict']: raise ValueError('Empty RF EMA model state')
            assert_precision(state['average_model_state_dict'], 'callbacks.'+name+'.average_model_state_dict')
        # All remaining callback state belongs to Lightning/RF-DETR. Preserve
        # it unchanged; ranking sentinels and callback-specific types are valid.
    if ema_count != 1: raise ValueError('Expected one RF EMA model state')
    if 'loops' not in checkpoint: raise ValueError('Incomplete RF state: loops')
    assert_control_state(checkpoint['lr_schedulers'], 'lr_schedulers')
    scaler = checkpoint.get(SCALER_KEY)
    if not isinstance(scaler, dict) or not scaler: raise ValueError('FP16 scaler state absent')
    assert_control_state(scaler, SCALER_KEY)
    for key in ('scale', 'growth_factor', 'backoff_factor', 'growth_interval', '_growth_tracker'):
        if key not in scaler: raise ValueError('Incomplete FP16 scaler: '+key)
    if (scaler['scale'] <= 0 or scaler['growth_factor'] <= 1
            or not 0 < scaler['backoff_factor'] < 1
            or not isinstance(scaler['growth_interval'], int) or scaler['growth_interval'] < 1
            or not isinstance(scaler['_growth_tracker'], int) or scaler['_growth_tracker'] < 0):
        raise ValueError('Invalid FP16 scaler state')


def checkpoint_io_type():
    """Check the completed payload, then delegate all I/O to Lightning."""
    from pytorch_lightning.plugins.io import CheckpointIO

    class ValidatedCheckpointIO(CheckpointIO):
        def __init__(self, inner):
            self.inner = inner

        def save_checkpoint(self, checkpoint, path, storage_options=None):
            validate_checkpoint(checkpoint)
            return self.inner.save_checkpoint(checkpoint, path, storage_options=storage_options)

        def load_checkpoint(self, *args, **kwargs):
            return self.inner.load_checkpoint(*args, **kwargs)

        def remove_checkpoint(self, path):
            return self.inner.remove_checkpoint(path)

        def teardown(self):
            return self.inner.teardown()

    return ValidatedCheckpointIO


def audit_framework():
    """CPU inspection of the exact installed Lightning class, not a guessed version."""
    import inspect
    import importlib.metadata
    from hashlib import sha256
    import torch
    from pytorch_lightning.callbacks import ModelCheckpoint
    from pytorch_lightning.trainer.connectors.checkpoint_connector import _CheckpointConnector
    from pytorch_lightning.plugins.precision import MixedPrecision
    if importlib.metadata.version('pytorch-lightning') != '2.6.6':
        raise ValueError('CPU lifecycle admission requires installed Lightning 2.6.6')
    if MixedPrecision.__qualname__ != SCALER_KEY:
        raise ValueError('Installed precision state key differs')
    if torch.cuda.is_initialized(): raise RuntimeError('Framework audit requires an uninitialized CUDA runtime')
    source = Path(inspect.getfile(ModelCheckpoint))
    connector_source = Path(inspect.getfile(_CheckpointConnector))
    precision_source = Path(inspect.getfile(MixedPrecision))
    method = inspect.getsource(ModelCheckpoint._ModelCheckpoint__init_monitor_mode)
    sentinels = {}
    for mode, expected in (('min', math.inf), ('max', -math.inf)):
        callback = ModelCheckpoint(mode=mode)
        state = callback.state_dict()
        if float(state['kth_value']) != expected or state['kth_best_model_path']:
            raise ValueError('Installed ModelCheckpoint sentinel contract differs')
        sentinels[mode] = str(float(state['kth_value']))
    return {'lightning':importlib.metadata.version('pytorch-lightning'),
            'source_file':str(source),'source_sha256':sha256(source.read_bytes()).hexdigest(),
            'initializer_source':method,'sentinels':sentinels,'cuda_initialized':torch.cuda.is_initialized(),
            'precision_key':SCALER_KEY,
            'connector_source_file':str(connector_source),
            'connector_source_sha256':sha256(connector_source.read_bytes()).hexdigest(),
            'precision_source_file':str(precision_source),
            'precision_source_sha256':sha256(precision_source.read_bytes()).hexdigest(),
            'dump_checkpoint_source':inspect.getsource(_CheckpointConnector.dump_checkpoint),
            'restore_precision_source':inspect.getsource(_CheckpointConnector.restore_precision_plugin_state),
            'precision_save_source':inspect.getsource(MixedPrecision.state_dict),
            'precision_load_source':inspect.getsource(MixedPrecision.load_state_dict)}


def callback_type():
    from pytorch_lightning import Callback
    import torch

    class RunBoundary(Callback):
        def __init__(self, identity, stop_file=None, interrupt_after=0):
            self.identity = identity
            self.stop_file = Path(stop_file) if stop_file else None
            self.interrupt_after = interrupt_after
            self.elapsed = 0.0
            self.started = perf_counter()
            self.epochs = []

        def on_train_epoch_start(self, trainer, module):
            self.epoch_started = perf_counter()

        def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
            loss = outputs.get('loss') if isinstance(outputs, dict) else outputs
            if loss is not None and not torch.isfinite(loss).all():
                raise ValueError('Nonfinite RF-DETR train loss')
            if self.stop_file and self.stop_file.is_file():
                # Stop only at an epoch boundary: a full epoch checkpoint remains resumable.
                self.requested = True

        def on_train_epoch_end(self, trainer, module):
            self.epochs.append({'epoch': trainer.current_epoch + 1,
                                'seconds': perf_counter() - self.epoch_started})
            if ((self.interrupt_after and trainer.current_epoch + 1 >= self.interrupt_after)
                    or (self.stop_file and self.stop_file.is_file())):
                trainer.should_stop = True

        def on_save_checkpoint(self, trainer, module, checkpoint):
            # This hook adds metadata only. Final training-state validation is
            # owned by CheckpointIO after every framework hook has completed.
            checkpoint['r12_identity'] = self.identity
            checkpoint['r12_telemetry'] = {
                'elapsed_seconds': self.elapsed + perf_counter() - self.started,
                'epoch_seconds': self.epochs,
                'peak_allocated_mib': torch.cuda.max_memory_allocated()/2**20 if module.device.type == 'cuda' else 0,
                'peak_reserved_mib': torch.cuda.max_memory_reserved()/2**20 if module.device.type == 'cuda' else 0,
                'device_total_mib': torch.cuda.get_device_properties(module.device).total_memory/2**20 if module.device.type == 'cuda' else 0}

        def on_load_checkpoint(self, trainer, module, checkpoint):
            if checkpoint['r12_identity'] != self.identity:
                raise ValueError('RF run/data/source/environment/recipe identity changed')
            validate_checkpoint(checkpoint)
            self.elapsed = checkpoint['r12_telemetry']['elapsed_seconds']
            self.epochs = checkpoint['r12_telemetry']['epoch_seconds']
            self.started = perf_counter()
            self.resumed = checkpoint

        def on_train_start(self, trainer, module):
            if not hasattr(self, 'resumed'): return
            saved = self.resumed
            if len(trainer.optimizers) != len(saved['optimizer_states']):
                raise ValueError('RF restored optimizer count differs')
            if trainer.global_step != saved['global_step']:
                raise ValueError('Lightning global-step restoration differs')
            for actual, expected in zip(trainer.optimizers, saved['optimizer_states']):
                if [g['lr'] for g in actual.param_groups] != [g['lr'] for g in expected['param_groups']]:
                    raise ValueError('Restored RF optimizer learning rates differ')
                states = actual.state_dict()['state']
                if set(states) != set(expected['state']): raise ValueError('RF optimizer state keys differ')
                for key, row in states.items():
                    for name in ('step', 'exp_avg', 'exp_avg_sq'):
                        if not torch.equal(row[name].cpu(), expected['state'][key][name].cpu()):
                            raise ValueError('RF restored optimizer moments differ')
            actual = [c.scheduler.state_dict() for c in trainer.lr_scheduler_configs]
            if actual != saved['lr_schedulers']: raise ValueError('RF scheduler restoration differs')
            if trainer.precision_plugin.scaler.state_dict() != saved[SCALER_KEY]:
                raise ValueError('RF scaler restoration differs')
            del self.resumed

    return RunBoundary


if __name__ == '__main__':
    import json
    print(json.dumps(audit_framework(), ensure_ascii=True, indent=2))
