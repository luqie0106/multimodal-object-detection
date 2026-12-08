import csv
import importlib.util
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace, ModuleType
import sys
import unittest
from unittest.mock import patch

from e05_competition_eval import CLASSES
import r12_rfdetr as rf
import r12_rf_setup as setup


class RFTests(unittest.TestCase):
    def test_nonsquare_geometry_and_all_classes_round_trip(self):
        detection = SimpleNamespace(xyxy=[[80,40,240,160]]*12,confidence=[.001]*12,class_id=list(range(12)))
        boxes=rf.convert_detections(detection,800,400)
        self.assertEqual([b.category for b in boxes],list(range(12)))
        for b in boxes:
            x,y,w,h=b.xywh
            self.assertAlmostEqual((x-w/2)*800,80)
            self.assertAlmostEqual((y+h/2)*400,160)
        self.assertEqual(boxes[0].confidence,.001)

    def test_bad_prediction_is_rejected_without_silent_clipping(self):
        for xyxy,category,confidence in [([-1,0,2,2],0,.5),([0,0,2,2],.5,.5),([0,0,2,2],0,float('nan'))]:
            with self.assertRaises(ValueError):
                rf.convert_detections(SimpleNamespace(xyxy=[xyxy],class_id=[category],confidence=[confidence]),10,10)

    def test_official_extra_output_slot_is_excluded_from_foreground_cache(self):
        detections=SimpleNamespace(xyxy=[[0,0,2,2]]*2,class_id=[11,12],confidence=[.1,.2])
        self.assertEqual([b.category for b in rf.convert_detections(detections,10,10)],[11])
        with self.assertRaises(ValueError):
            rf.convert_detections(SimpleNamespace(xyxy=[[0,0,2,2]],class_id=[13],confidence=[.1]),10,10)

    def test_hardlinks_share_payload_but_not_metadata_and_unlink_is_safe(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'deim';target=root/'rf';source.mkdir();target.mkdir()
            for name in ('torch','torchvision'):
                (source/name).mkdir();(source/name/'payload.dll').write_bytes(b'payload')
                dist=source/(name+'-2.0.dist-info');dist.mkdir()
                (dist/'METADATA').write_text(f'Name: {name}\nVersion: 2.0\n')
                with (dist/'RECORD').open('w') as f:
                    csv.writer(f).writerows([(name+'/payload.dll','',''),(dist.name+'/METADATA','',''),(dist.name+'/RECORD','','')])
            report=setup.share_payloads(source,target)
            self.assertEqual(report['shared_logical_bytes'],14)
            self.assertTrue(os.path.samefile(source/'torch/payload.dll',target/'torch/payload.dll'))
            self.assertFalse(os.path.samefile(source/'torch-2.0.dist-info/METADATA',target/'torch-2.0.dist-info/METADATA'))
            self.assertEqual(setup.share_payloads(source,target),report)
            (target/'torch/payload.dll').unlink()
            self.assertEqual((source/'torch/payload.dll').read_bytes(),b'payload')

    def test_pip_plan_cannot_upgrade_or_reinstall_shared_torch(self):
        setup.reject_torch_mutation({'install':[{'metadata':{'name':'transformers'}}]})
        for name in ('torch','TorchVision'):
            with self.assertRaisesRegex(ValueError,'mutate shared Torch'):
                setup.reject_torch_mutation({'install':[{'metadata':{'name':name}}]})

    def test_profiles_are_finite_and_schedule_is_identical_for_smoke(self):
        plan,p=rf.recipe('M-768-b2-a8')
        self.assertEqual(plan['epochs'],100)
        self.assertEqual(plan['train']['epochs'],100)
        self.assertEqual(plan['train']['checkpoint_interval'],101)
        self.assertEqual(plan['train']['warmup_epochs'],2)
        self.assertEqual(plan['train']['eval_interval'],10)
        self.assertEqual(plan['train']['lr_scheduler'],'cosine')
        for p in plan['smoke_profiles']:
            self.assertEqual(p['batch_size']*p['grad_accum_steps'],16)
            self.assertEqual(p['resolution']%32,0)
        with self.assertRaises(ValueError):rf.recipe('unregistered')

    def test_pinned_official_cosine_spans_100_epochs_and_restores(self):
        import ast
        import math
        import typing
        import torch
        path=Path('runs/val/mmd-r12-source-audit/src/rfdetr/training/module_model.py')
        if not path.exists():
            import rfdetr
            path=Path(rfdetr.__file__).parent/'training/module_model.py'
        node=next(n for n in ast.parse(path.read_text(encoding='utf-8')).body
                  if isinstance(n,ast.FunctionDef) and n.name=='_build_managed_scheduler')
        scope={'torch':torch,'math':math,'cast':typing.cast,'_MANAGED_SCHEDULER_DEFAULTS':{'min_factor':0.1,'lr_drop':100}}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),node],type_ignores=[])),str(path),'exec'),scope)
        plan,_=rf.recipe('M-768-b2-a8');tc=SimpleNamespace(**plan['train'])
        optimizer=torch.optim.AdamW([torch.nn.Parameter(torch.ones(1))],lr=tc.lr)
        scheduler=scope['_build_managed_scheduler'](optimizer,tc,10000,100,200)
        factor=scheduler.lr_lambdas[0]
        self.assertEqual(factor(0),0);self.assertEqual(factor(200),1)
        self.assertGreater(factor(6000),0.4)
        self.assertAlmostEqual(factor(10000),0.1)
        scheduler.last_epoch=6000;state=scheduler.state_dict()
        resumed=scope['_build_managed_scheduler'](optimizer,tc,10000,100,200)
        resumed.load_state_dict(state)
        self.assertEqual(resumed.last_epoch,6000)
        self.assertEqual(resumed.lr_lambdas[0](6100),factor(6100))

    def test_compliance_requires_full_lineage_and_evidence(self):
        with TemporaryDirectory() as tmp,patch.object(rf,'WEIGHTS',Path(tmp)):
            path=Path(tmp)/'compliance.json'
            for record in ({'approved':False},{'approved':True,'evidence':'yes'},
                           {'approved':True,'evidence':'','lineage':'DINOv2 LVD-142M + official COCO'}):
                path.write_text(json.dumps(record))
                with self.assertRaises(ValueError):rf.compliance()
            path.write_text(json.dumps({'approved':True,'evidence':'organizer written confirmation','lineage':'DINOv2 LVD-142M + official COCO'}))
            self.assertEqual(len(rf.compliance()),64)


class TensorTests(unittest.TestCase):
    def test_r7_precision_regressions_rejected(self):
        import torch
        from r12_rf_runtime import assert_precision
        for v in (torch.ones(2).half(),torch.tensor([float('inf')]),torch.tensor([float('nan')])):
            with self.assertRaises(ValueError):assert_precision({'optimizer':[v]})
        assert_precision({'model':torch.ones(2),'counter':torch.ones(1,dtype=torch.int64)})

    def test_callback_full_state_save_stop_and_restore(self):
        import torch
        from r12_rf_runtime import callback_type
        module=ModuleType('pytorch_lightning');module.Callback=object
        with patch.dict(sys.modules,pytorch_lightning=module):
            Callback=callback_type()
        ident={'recipe':'fixed100'};cb=Callback(ident,interrupt_after=1)
        trainer=SimpleNamespace(current_epoch=0,should_stop=False,global_step=9)
        cb.on_train_epoch_start(trainer,None);cb.on_train_epoch_end(trainer,None)
        self.assertTrue(trainer.should_stop)
        optimizer=torch.optim.AdamW([torch.nn.Parameter(torch.ones(1))],lr=.01)
        param=optimizer.param_groups[0]['params'][0];param.grad=torch.ones(1);optimizer.step()
        state=optimizer.state_dict()
        checkpoint={'state_dict':{'model.w':torch.ones(1)},'optimizer_states':[state],
                    'callbacks':{'ema':{'average_model_state_dict':{'w':torch.ones(1)},'latest_update_step':9}},'global_step':9,
                    'lr_schedulers':[{'last_epoch':1}],'loops':{},
                    'MixedPrecision':{'scale':65536.,'growth_factor':2.,'backoff_factor':.5,'growth_interval':2000,'_growth_tracker':9}}
        # Metadata hook accepts a not-yet-final payload; only CheckpointIO may
        # demand complete precision/optimizer/scheduler state.
        partial={}
        cb.on_save_checkpoint(trainer,SimpleNamespace(device=torch.device('cpu')),partial)
        self.assertEqual(partial['r12_identity'],ident)
        with patch.object(torch.cuda,'max_memory_allocated',return_value=20),patch.object(torch.cuda,'max_memory_reserved',return_value=30),patch.object(torch.cuda,'get_device_properties',return_value=SimpleNamespace(total_memory=8*2**30)):
            cb.on_save_checkpoint(trainer,SimpleNamespace(device=torch.device("cuda:0")),checkpoint)
        loaded=Callback(ident);loaded.on_load_checkpoint(trainer,None,checkpoint)
        trainer.optimizers=[optimizer];trainer.lr_scheduler_configs=[SimpleNamespace(scheduler=SimpleNamespace(state_dict=lambda:{'last_epoch':1}))]
        trainer.precision_plugin=SimpleNamespace(scaler=SimpleNamespace(state_dict=lambda:checkpoint['MixedPrecision']))
        loaded.on_train_start(trainer,None)
        with self.assertRaisesRegex(ValueError,'identity'):
            Callback({'recipe':'changed'}).on_load_checkpoint(trainer,None,checkpoint)
        self.assertEqual(checkpoint['r12_telemetry']['device_total_mib'],8192)


if __name__=='__main__':unittest.main()
