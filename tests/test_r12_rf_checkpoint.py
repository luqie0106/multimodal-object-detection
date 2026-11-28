"""Numerical training state and framework ranking state have distinct contracts."""
import ast
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch
from r12_rf_runtime import validate_checkpoint


def checkpoint():
    return {'state_dict':{'w':torch.ones(2),'bn.running_var':torch.ones(2)},
        'optimizer_states':[{'state':{0:{'step':torch.tensor(1.),'exp_avg':torch.ones(2),'exp_avg_sq':torch.ones(2)}}}],
        'callbacks':{'ema':{'average_model_state_dict':{'w':torch.ones(2)},'latest_update_step':1}},
        'lr_schedulers':[{'base_lrs':[.0001],'last_epoch':88,'_last_lr':[.0001]}],
        'loops':{'epoch_loop':{'batch_progress':{'total':{'completed':704}}}},
        'MixedPrecision':{'scale':65536.,'growth_factor':2.,'backoff_factor':.5,'growth_interval':2000,'_growth_tracker':88}}


class CheckpointTests(unittest.TestCase):
    def test_completed_save_boundary_and_native_io_delegation(self):
        from unittest.mock import Mock, patch
        from types import ModuleType
        import sys
        from r12_rf_runtime import checkpoint_io_type
        plugin=ModuleType('pytorch_lightning.plugins.io');plugin.CheckpointIO=object
        with patch.dict(sys.modules, {'pytorch_lightning.plugins.io':plugin}):
            Wrapper=checkpoint_io_type()
        inner=Mock();io=Wrapper(inner)
        payload=checkpoint();del payload['MixedPrecision']
        with self.assertRaisesRegex(ValueError,'scaler state absent'):
            io.save_checkpoint(payload,'last.ckpt')
        inner.save_checkpoint.assert_not_called()
        payload=checkpoint();io.save_checkpoint(payload,'last.ckpt')
        inner.save_checkpoint.assert_called_once_with(payload,'last.ckpt',storage_options=None)
        io.load_checkpoint('last.ckpt',map_location='cpu',weights_only=False)
        inner.load_checkpoint.assert_called_once_with('last.ckpt',map_location='cpu',weights_only=False)
        io.remove_checkpoint('last.ckpt');inner.remove_checkpoint.assert_called_once_with('last.ckpt')

    def test_official_modelcheckpoint_sentinels_survive_save_and_load(self):
        # Windows executes the actual installed class. Local CPU regression uses
        # the unchanged official initialization method, not an invented sentinel.
        try:
            from pytorch_lightning.callbacks import ModelCheckpoint
        except ImportError:
            path=Path('runs/val/mmd-r12-source-audit/lightning-2.6.1-model_checkpoint.py')
            tree=ast.parse(path.read_text(encoding='utf-8'))
            cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='ModelCheckpoint')
            method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='__init_monitor_mode')
            scope={'torch':torch,'Tensor':torch.Tensor,'MisconfigurationException':ValueError}
            exec(compile(ast.Module(body=[method],type_ignores=[]),str(path),'exec'),scope)
            initialize=scope['__init_monitor_mode']
            ModelCheckpoint=None
        for mode in ('min','max'):
            if ModelCheckpoint:
                callback=ModelCheckpoint(mode=mode);state=callback.state_dict();name=callback.state_key
            else:
                callback=SimpleNamespace();initialize(callback,mode)
                state={'kth_value':callback.kth_value,'kth_best_model_path':'','best_k_models':{},'best_model_score':None}
                name="ModelCheckpoint{'monitor': None, 'mode': '"+mode+"'}"
            payload=checkpoint();payload['callbacks'][name]=state
            before=state['kth_value'].clone()
            validate_checkpoint(payload);validate_checkpoint(deepcopy(payload))
            self.assertTrue(torch.equal(state['kth_value'],before))

    def test_model_buffers_optimizer_and_ema_stay_strict(self):
        for bad in (torch.tensor([float('inf')]),torch.tensor([float('nan')]),torch.ones(1).half()):
            for field in ('model','buffer','optimizer','ema'):
                payload=checkpoint()
                if field=='model':payload['state_dict']['w']=bad
                elif field=='buffer':payload['state_dict']['bn.running_var']=bad
                elif field=='optimizer':payload['optimizer_states'][0]['state'][0]['exp_avg_sq']=bad
                else:payload['callbacks']['ema']['average_model_state_dict']['w']=bad
                with self.assertRaises(ValueError):validate_checkpoint(payload)

    def test_callback_management_is_preserved_without_numeric_interpretation(self):
        import io
        payload=checkpoint()
        name="BestModelCallback{'monitor': 'val/mAP_50_95', 'mode': 'max', 'every_n_train_steps': 0, 'every_n_epochs': 1, 'train_time_interval': None}"
        state={'kth_value':torch.tensor(-float('inf')), 'best_model_score':None,
               'framework_metric':torch.tensor(float('inf'),dtype=torch.float64)}
        payload['callbacks'][name]=state
        payload['callbacks']['framework-owned']={'sentinel':float('inf')}
        validate_checkpoint(payload)
        buffer=io.BytesIO();torch.save(payload,buffer);buffer.seek(0)
        restored=torch.load(buffer,weights_only=False);validate_checkpoint(restored)
        self.assertEqual(float(restored['callbacks'][name]['kth_value']),-float('inf'))
        self.assertEqual(restored['callbacks'][name]['framework_metric'].dtype,torch.float64)
        self.assertIs(payload['callbacks'][name],state)

    def test_installed_rfdetr_bestmodel_callback_state(self):
        import importlib.util
        from tempfile import TemporaryDirectory
        if importlib.util.find_spec('rfdetr') is None:
            self.skipTest('RF-DETR is installed on Windows; native callback check runs there')
        from rfdetr.training.callbacks import BestModelCallback
        with TemporaryDirectory() as tmp:
            callback=BestModelCallback(output_dir=tmp,monitor_regular='val/mAP_50_95',
                monitor_ema='val/ema_mAP_50_95',evaluates_base_model=True,run_test=False,
                skip_best_epochs=0,smooth_alpha=0.6)
            payload=checkpoint();state=callback.state_dict()
            payload['callbacks'][callback.state_key]=state
            validate_checkpoint(payload)
            self.assertIs(payload['callbacks'][callback.state_key],state)

    def test_control_precision_and_scaler_semantics(self):
        payload=checkpoint();payload['lr_schedulers'][0]['control']=torch.tensor(1.,dtype=torch.float64)
        validate_checkpoint(payload)
        for field,value in (('scale',0.),('scale',float('inf')),('backoff_factor',2.),('_growth_tracker',-1)):
            bad=deepcopy(payload);bad['MixedPrecision'][field]=value
            with self.assertRaises(ValueError):validate_checkpoint(bad)
        payload['lr_schedulers'][0]['_last_lr']=[float('inf')]
        with self.assertRaises(ValueError):validate_checkpoint(payload)


if __name__=='__main__':unittest.main()
