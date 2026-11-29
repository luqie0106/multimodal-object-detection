import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import r17_astra_deim as r


class R17Contracts(unittest.TestCase):
    def setUp(self):
        self.p=r.plan(r.ROOT/'mmd_r17_astra_deim_tail.json')

    def source(self):
        ops=[{'type':x} for x in ('Mosaic','RandomPhotometricDistort','RandomZoomOut','RandomIoUCrop','RandomHorizontalFlip','Resize','Normalize','ConvertBoxes')]
        return {'DINOv3STAs':{},'HGNetv2':{},'optimizer':{'lr':5e-4,'params':[{'lr':1.25e-5},{'weight_decay':0}]},
                'ema':{},'DEIMCriterion':{'matcher':{}},'lr_scheduler':{'old':True},
                **{key:{'dataset':{'transforms':{'ops':copy.deepcopy(ops)}},'collate_fn':{}} for key in ('train_dataloader','val_dataloader')}}

    def test_resolution_pair_only_changes_geometry(self):
        source=self.source(); original=copy.deepcopy(source)
        low=r.effective(self.p,source,{'dataset':'train-only'},Path('local'),True)
        high=r.effective({**self.p,'imgsz':1280},source,{'dataset':'train-only'},Path('local'),True)
        self.assertEqual(source,original)
        high['eval_spatial_size']=low['eval_spatial_size']
        high['train_dataloader']['collate_fn']['base_size']=1024
        for key in ('train_dataloader','val_dataloader'):
            for op in high[key]['dataset']['transforms']['ops']:
                if op['type']=='Resize': op['size']=[1024,1024]
        self.assertEqual(low,high)
        self.assertEqual(low['train_dataloader']['num_workers'],0)
        self.assertFalse(low['use_amp'])
        self.assertEqual(low['device'],'cpu')
        self.assertNotIn('lr_scheduler',low)
        self.assertEqual(low['optimizer']['params'][0]['lr'],6.25e-7)
        self.assertEqual(low['train_dataloader']['dataset']['transforms']['policy'],None)
        self.assertEqual([x['type'] for x in low['train_dataloader']['dataset']['transforms']['ops']],
                         ['RandomHorizontalFlip','Resize','Normalize','ConvertBoxes'])

    def test_unsupported_batch_is_not_silent_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'plan.json'; path.write_text(json.dumps({**self.p,'batch_size':1,'accumulate':16}))
            with self.assertRaises(ValueError): r.plan(path)

    def test_active_upstream_is_rejected_before_parent_open(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(r,'ROOT',Path(tmp)):
            with self.assertRaisesRegex(RuntimeError,'not successfully exited'): r.upstream_ready(self.p)

    def test_approval_bound_to_exact_recipe_and_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'approval.json'
            a={'approved':True,'approved_by_user':'synthetic unit test only',
               'recipe_sha256':hashlib.sha256(json.dumps(self.p,sort_keys=True).encode()).hexdigest(),
               'runtime_sha256':r.digest(r.__file__),'operations':['cuda_smoke']}
            path.write_text(json.dumps(a))
            r.require_approval(self.p,path,'cuda_smoke')
            with self.assertRaises(PermissionError): r.require_approval({**self.p,'imgsz':1280},path,'cuda_smoke')
            with self.assertRaises(PermissionError): r.require_approval(self.p,path,'train')


if __name__=='__main__': unittest.main()
