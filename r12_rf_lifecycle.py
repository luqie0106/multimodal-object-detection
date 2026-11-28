"""CPU-only admission using installed Lightning and real RF-DETR callbacks."""
import argparse
from copy import deepcopy
import json
import inspect
from pathlib import Path
from types import SimpleNamespace

from r12_rf_runtime import audit_framework, callback_type, checkpoint_io_type, validate_checkpoint, SCALER_KEY


def run(output):
    import torch
    from pytorch_lightning import LightningModule, Trainer, seed_everything
    from pytorch_lightning.callbacks import ModelCheckpoint
    from pytorch_lightning.plugins.precision import MixedPrecision
    from rfdetr.config import RFDETRMediumConfig, TrainConfig
    from rfdetr.training import RFDETRModelModule
    from rfdetr.training.callbacks import RFDETREMACallback, BestModelCallback
    from torch.utils.data import DataLoader, TensorDataset
    output.mkdir(parents=True, exist_ok=False)
    audit = audit_framework()
    # CUDA builds may query capture status even for a CPU AdamW step. Record
    # the installed implementation rather than equating context init with GPU work.
    audit['optimizer_cuda_capture_check_source'] = inspect.getsource(
        torch.optim.Optimizer._cuda_graph_capture_health_check)
    (output/'framework.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    config = RFDETRMediumConfig(resolution=1024)
    assert config.patch_size == 16 and config.num_windows == 2
    assert config.resolution % (config.patch_size * config.num_windows) == 0
    assert config.positional_encoding_size == 64
    seed_everything(0)
    events = []

    class Tiny(LightningModule):
        def __init__(self):
            super().__init__()
            # BestModelCallback's regular/EMA/fit-end writers resolve all three:
            # model weights, serialized TrainConfig and concrete ModelConfig.
            # Use the real config types so their serialization/name contract is
            # exercised, while the numerical workload remains a tiny CPU model.
            self.model_config = config.model_copy(deep=True)
            self.train_config = TrainConfig(dataset_dir=str(output), output_dir=str(output),
                epochs=100, batch_size=2, grad_accum_steps=8, amp_dtype='fp16',
                use_ema=True, run_test=False, class_names=['cpu-fixture'])
            self.model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.BatchNorm1d(4), torch.nn.Linear(4, 1))

        def on_save_checkpoint(self, checkpoint):
            # Reuse the official description hook also used by production .ckpt
            # files; keep synthetic weights confined to this CPU audit directory.
            RFDETRModelModule.on_save_checkpoint(self, checkpoint)

        def training_step(self, batch, batch_idx):
            x, y = batch
            assert x.device.type == y.device.type == self.device.type == 'cpu'
            return (self.model(x).float()-y).square().mean()

        def configure_optimizers(self):
            optimizer = torch.optim.AdamW(self.parameters(), lr=.001)
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=.9)
            return {'optimizer':optimizer, 'lr_scheduler':scheduler}

    Boundary = callback_type()

    class Probe(Boundary):
        def on_save_checkpoint(self, trainer, module, checkpoint):
            events.append({'event':'callback-save', 'epoch':trainer.current_epoch,
                           'precision_present':SCALER_KEY in checkpoint, 'keys':list(checkpoint)})
            super().on_save_checkpoint(trainer, module, checkpoint)

        def on_train_start(self, trainer, module):
            if hasattr(self, 'resumed'):
                saved = self.resumed
                for key, tensor in module.state_dict().items():
                    assert torch.equal(tensor.cpu(), saved['state_dict'][key].cpu()), key
                ema = next(c for c in trainer.callbacks if isinstance(c, RFDETREMACallback))
                expected = saved['callbacks'][ema.state_key]
                actual = ema.state_dict()
                assert actual['latest_update_step'] == expected['latest_update_step']
                for key, tensor in actual['average_model_state_dict'].items():
                    assert torch.equal(tensor.cpu(), expected['average_model_state_dict'][key].cpu()), key
                best = next(c for c in trainer.callbacks if isinstance(c, BestModelCallback))
                assert float(best.state_dict()['kth_value']) == float(saved['callbacks'][best.state_key]['kth_value'])
                events.append({'event':'restored-before-next-batch', 'global_step':trainer.global_step,
                               'model_buffers_ema':True})
            super().on_train_start(trainer, module)

    loader = DataLoader(TensorDataset(torch.randn(8,4), torch.randn(8,1)), batch_size=2)
    identity = {'test':'installed-cpu-lifecycle'}

    # Exercise the installed callback's complete description chain before fit,
    # including model-name resolution and schema/config serialization.
    first_model = Tiny()
    args, name, model_config = BestModelCallback._resolve_model_description(
        SimpleNamespace(datamodule=None), first_model, first_model.model.state_dict())
    description = BestModelCallback._model_description(args, name, model_config)
    assert description['model_name'] == 'RFDETRMedium'
    assert description['model_config']['resolution'] == 1024
    assert description['model_config']['positional_encoding_size'] == 64
    assert description['args']['class_names'] == ['cpu-fixture']

    def check_fit_end_exports(checkpoint):
        # These are written by the real BestModelCallback.on_fit_end, not by
        # this fixture. Check description parity and exported EMA numerical state.
        exported = torch.load(output/'last_ema.pth', map_location='cpu', weights_only=False)
        for key, expected in description.items():
            assert checkpoint[key] == expected, key
            assert exported[key] == expected, key
        ema = next(state['average_model_state_dict'] for state in checkpoint['callbacks'].values()
                   if 'average_model_state_dict' in state)
        expected_weights = {key.removeprefix('module.model.'):value for key,value in ema.items()
                            if key.startswith('module.model.')}
        assert expected_weights and set(exported['model']) == set(expected_weights)
        for key, tensor in expected_weights.items():
            assert torch.equal(exported['model'][key].cpu(), tensor.cpu()), key
        events.append({'event':'fit-end-export-verified', 'epoch':checkpoint['epoch'],
                       'description':True, 'ema_weights':True})

    def trainer(stop):
        callbacks = [RFDETREMACallback(), Probe(identity, interrupt_after=stop),
            ModelCheckpoint(dirpath=str(output), filename='last', every_n_epochs=1,
                save_top_k=1, save_on_train_epoch_end=True, enable_version_counter=False,
                auto_insert_metric_name=False),
            ModelCheckpoint(dirpath=str(output), filename='checkpoint_{epoch}', every_n_epochs=101,
                save_top_k=-1, save_on_train_epoch_end=True, enable_version_counter=False),
            BestModelCallback(output_dir=str(output), monitor_regular='val/mAP_50_95',
                monitor_ema='val/ema_mAP_50_95', evaluates_base_model=True,
                run_test=False, skip_best_epochs=0, smooth_alpha=.6)]
        # Real AMP plugin + real CPU GradScaler; computation stays on CPU.
        precision = MixedPrecision('16-mixed', 'cpu', scaler=torch.amp.GradScaler('cpu', init_scale=128.))
        result = Trainer(accelerator='cpu', devices=1, max_epochs=100,
            accumulate_grad_batches=8, callbacks=callbacks, plugins=[precision],
            logger=False, enable_progress_bar=False, enable_model_summary=False,
            num_sanity_val_steps=0, check_val_every_n_epoch=10)
        result.strategy.checkpoint_io = checkpoint_io_type()(result.strategy.checkpoint_io)
        return result

    def check_cpu_execution(trainer):
        assert trainer.strategy.root_device.type == 'cpu'
        for tensor in (*trainer.lightning_module.parameters(), *trainer.lightning_module.buffers()):
            assert tensor.device.type == 'cpu'
        for optimizer in trainer.optimizers:
            for state in optimizer.state.values():
                for value in state.values():
                    if isinstance(value, torch.Tensor):
                        assert value.device.type == 'cpu'
        ema = next(c for c in trainer.callbacks if isinstance(c, RFDETREMACallback))
        for value in ema.state_dict()['average_model_state_dict'].values():
            assert value.device.type == 'cpu'

    first = trainer(1)
    first.fit(first_model, train_dataloaders=loader)
    check_cpu_execution(first)
    saved = torch.load(output/'last.ckpt', map_location='cpu', weights_only=False)
    validate_checkpoint(saved)
    assert saved['epoch'] == 0 and saved['optimizer_states'][0]['state']
    check_fit_end_exports(saved)
    before = deepcopy(saved)
    second = trainer(2)
    second.fit(Tiny(), train_dataloaders=loader, ckpt_path=str(output/'last.ckpt'))
    check_cpu_execution(second)
    after = torch.load(output/'last.ckpt', map_location='cpu', weights_only=False)
    validate_checkpoint(after)
    check_fit_end_exports(after)
    assert after['epoch'] == 1 and after['global_step'] > before['global_step']
    assert any(e['event'] == 'restored-before-next-batch' for e in events)
    report = {'passed':True, 'lightning':audit['lightning'], 'precision_key':SCALER_KEY,
        'resolution':config.resolution, 'positional_encoding_size':config.positional_encoding_size,
        'epoch1_global_step':before['global_step'], 'epoch2_global_step':after['global_step'],
        'cpu_execution_verified':True,
        'cuda_initialized':torch.cuda.is_initialized(), 'events':events}
    (output/'lifecycle.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report))
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    run(p.parse_args().output)
