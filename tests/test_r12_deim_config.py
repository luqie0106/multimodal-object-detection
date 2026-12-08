"""Run pinned official YAML includes/merge/config/loader construction on CPU."""
import ast
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import sys
import typing
import unittest
from unittest.mock import patch

import torch
import yaml
import r11_deim as deim

SOURCE = Path('runs/val/mmd-r11-source-audit/deim')
if not (SOURCE/'engine/core/_config.py').is_file(): SOURCE = Path('external/DEIM')


def official_config():
    # Execute upstream functions/classes verbatim. Only IoC dataset creation is
    # substituted with an in-memory CPU dataset; no YAML merge or batch logic is mocked.
    ns = dict(torch=torch, nn=torch.nn, optim=torch.optim, Dataset=torch.utils.data.Dataset,
              DataLoader=torch.utils.data.DataLoader, Optimizer=torch.optim.Optimizer,
              LRScheduler=torch.optim.lr_scheduler.LRScheduler,
              GradScaler=torch.cuda.amp.GradScaler, SummaryWriter=object,
              Path=Path, Callable=typing.Callable, List=typing.List, Dict=typing.Dict, Any=typing.Any, Optional=typing.Optional, __name__='engine.core.yaml_config', __package__='engine.core')
    tree = ast.parse((SOURCE/'engine/core/_config.py').read_text(encoding='utf-8'))
    exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n, ast.ClassDef)],type_ignores=[]),'official/_config.py','exec'),ns)
    utils = ast.parse((SOURCE/'engine/core/yaml_utils.py').read_text(encoding='utf-8'))
    ns['GLOBAL_CONFIG']={}
    exec(compile(ast.Module(body=[n for n in utils.body if not isinstance(n,ast.ImportFrom)],type_ignores=[]),'official/yaml_utils.py','exec'),ns)
    def create(name, config, batch_size):
        assert 'total_batch_size' not in config[name]
        return torch.utils.data.DataLoader(list(range(4)),batch_size=batch_size,num_workers=0)
    ns['create']=create
    cfg=ast.parse((SOURCE/'engine/core/yaml_config.py').read_text(encoding='utf-8'))
    exec(compile(ast.Module(body=[n for n in cfg.body if isinstance(n,ast.ClassDef)],type_ignores=[]),'official/yaml_config.py','exec'),ns)
    # Upstream get_rank_batch_size lazily imports the actual single-rank boundary.
    engine=ModuleType('engine');core=ModuleType('engine.core');misc=ModuleType('engine.misc')
    ns['__name__']='engine.core.yaml_config';ns['__package__']='engine.core'
    core.YAMLConfig=ns['YAMLConfig'];misc.dist_utils=SimpleNamespace(get_world_size=lambda:1)
    return ns['YAMLConfig'],{'engine':engine,'engine.core':core,'engine.misc':misc}


class ConfigTests(unittest.TestCase):
    def test_original_second_load_reintroduces_removed_inherited_batch_key(self):
        Config, modules=official_config()
        with TemporaryDirectory() as tmp:
            original=Config(str(SOURCE/'configs/deim_dfine/deim_hgnetv2_l_coco.yml'))
            data=original.yaml_cfg;data.pop('__include__',None)
            data['train_dataloader'].pop('total_batch_size')
            data['train_dataloader']['batch_size']=2
            path=Path(tmp)/'old.yml';deim.write_json(path,data)
            reproduced=Config(str(path))
            with self.assertRaisesRegex(AssertionError,'choosed one'):
                reproduced.get_rank_batch_size(reproduced.yaml_cfg['train_dataloader'])

    def test_all_profiles_after_real_include_reload_and_cpu_loader_build(self):
        Config,modules=official_config()
        plan,_=deim.recipe('L-1024-b2')
        with TemporaryDirectory() as tmp,patch.dict(sys.modules,modules),patch.object(deim,'prepared',return_value={'dataset':tmp}):
            for profile in plan['smoke_profiles']:
                with self.subTest(profile=profile['id']):
                    run=Path(tmp)/profile['id'];run.mkdir()
                    args=SimpleNamespace(profile=profile['id'],upstream=SOURCE.resolve(),data_root=Path(tmp))
                    baseline=Config(str(SOURCE/f'configs/deim_dfine/deim_hgnetv2_{profile["scale"].lower()}_coco.yml')).yaml_cfg['optimizer']
                    cfg,actual,p=deim.configuration(args,run)
                    for name,expected in (('train_dataloader',p['batch']),('val_dataloader',1)):
                        self.assertNotIn('batch_size',cfg.yaml_cfg[name])
                        self.assertEqual(cfg.yaml_cfg[name]['total_batch_size'],expected)
                        loader=getattr(cfg,name)
                        self.assertEqual(loader.batch_size,expected)
                    self.assertEqual(p['batch']*p['accumulate'],2)
                    self.assertEqual(cfg.epoches,100);self.assertEqual(cfg.flat_epoch,50)
                    self.assertEqual(cfg.no_aug_epoch,12);self.assertEqual(cfg.warmup_iter,3*(1400//p['batch']))
                    self.assertEqual(cfg.yaml_cfg['optimizer']['lr'],baseline['lr']*2/32)
                    self.assertTrue(cfg.use_amp);self.assertTrue(cfg.use_ema)
                    self.assertFalse(cfg.yaml_cfg['HGNetv2']['pretrained'])
                    self.assertIsNotNone(cfg.lr_gamma);self.assertIsNotNone(cfg.print_freq)
                    # Repeat config instantiation in this process too, without changing the effective recipe.
                    again,_,_=deim.configuration(args,run)
                    self.assertEqual(again.train_dataloader.batch_size,p['batch'])


if __name__=='__main__':unittest.main()
