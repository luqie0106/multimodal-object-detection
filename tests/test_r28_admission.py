"""Admission boundaries independent of CUDA and local competition image storage."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import r28_deimv2 as R


class AdmissionTests(unittest.TestCase):
    def test_json_scientific_lr_restores_numeric_optimizer(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            exact = {'lr': .00025, 'params': [{'params': 'backbone', 'lr': 5e-6}]}
            (folder / 'effective_config.yml').write_text(json.dumps({'optimizer': exact}))
            cfg = SimpleNamespace(yaml_cfg={'optimizer': {'lr': .00025, 'params': [{'lr': '5e-06'}]}})
            with patch.object(R, 'original_configuration', return_value=cfg):
                result = R.configuration({}, folder)
            self.assertEqual(result.yaml_cfg['optimizer'], exact)
            self.assertIsInstance(result.yaml_cfg['optimizer']['params'][0]['lr'], float)

    def test_source_recipe_cannot_be_mistaken_for_large_or_o365(self):
        p = json.loads((R.ROOT / 'mmd_r28_deimv2_x.json').read_bytes())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'recipe.json'
            a = SimpleNamespace(config=path, name='mmd-r28-test')
            path.write_text(json.dumps(p))
            self.assertEqual(R.plan(a)['matcher_change_epoch'], 83)
            for key, value in [('upstream_config', 'configs/deimv2/deimv2_dinov3_l_coco.yml'),
                               ('training_images', 2000), ('imgsz', 640)]:
                changed = {**p, key: value}
                path.write_text(json.dumps(changed))
                with self.assertRaises(ValueError):
                    R.plan(a)
            path.write_text(json.dumps(p))
            a.name = 'mmd-r15-existing'
            with self.assertRaises(ValueError):
                R.plan(a)

    def test_x_transfer_allows_only_class_and_spatial_changes(self):
        import torch
        import sys
        from types import ModuleType

        class Model:
            def __init__(self):
                self.state = {'backbone.weight': torch.ones(2),
                              'decoder.anchors': torch.ones(1), 'decoder.valid_mask': torch.ones(1, dtype=torch.bool),
                              'decoder.decoder.up': torch.ones(1), 'decoder.decoder.reg_scale': torch.ones(1),
                              'decoder.up': torch.ones(1), 'decoder.reg_scale': torch.ones(1),
                              'decoder.denoising_class_embed.weight': torch.zeros(13, 256)}
                for head in ['enc_score_head', *[f'dec_score_head.{i}' for i in range(6)]]:
                    self.state['decoder.' + head + '.weight'] = torch.zeros(12, 256)
                    self.state['decoder.' + head + '.bias'] = torch.zeros(12)

            def state_dict(self):
                return self.state

            def load_state_dict(self, state, strict=False):
                missing = set(self.state) - set(state)
                self.state.update(state)
                return SimpleNamespace(missing_keys=missing, unexpected_keys=[])

        state = deepcopy(Model().state)
        for alias in R.base.ALIASES:
            state.pop(alias)
        for key in list(state):
            if R.CLASS_HEAD.fullmatch(key):
                state[key] = torch.zeros((81 if 'denoising' in key else 80, *state[key].shape[1:]))

        class Open:
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def metadata(self): return R.base.ALIASES

        safetensors = ModuleType('safetensors')
        safetensors.safe_open = lambda *args, **kwargs: Open()
        loader = ModuleType('safetensors.torch')
        loader.load_file = lambda *args, **kwargs: deepcopy(state)
        with patch.dict(sys.modules, {'safetensors': safetensors, 'safetensors.torch': loader}), \
                patch.object(R, 'assert_fp32'), patch.object(R.base, 'verify_qkv_masks'):
            result = R.transfer(Model(), Path('unused'))
            self.assertEqual(len(result['skipped']), 17)
            del state['backbone.weight']
            with self.assertRaisesRegex(ValueError, 'Missing pretrained tensor'):
                R.transfer(Model(), Path('unused'))


if __name__ == '__main__':
    unittest.main()
