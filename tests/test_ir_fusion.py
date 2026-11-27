"""Tests for the RGB+IR fusion stems (M1 branch, M2 gate). Needs torch and ultralytics (run on the server)."""

import sys
import unittest
from copy import deepcopy
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ultralytics.nn.modules.block import RGBIRFusion  # noqa: E402
from ultralytics.nn.tasks import DetectionModel  # noqa: E402
import train_bt  # noqa: E402


def rgb_model():
    torch.manual_seed(0)
    return DetectionModel(str(ROOT / "ultralytics/cfg/models/11/yolo11.yaml"), ch=3, nc=12, verbose=False)


class RGBIRFusionTests(unittest.TestCase):
    def test_zero_residual_equals_rgb_stem_for_any_infrared(self):
        for gate in (False, True):
            module = RGBIRFusion(6, 16, 3, 2, gate=gate).eval()
            x = torch.rand(2, 6, 32, 32)
            y = x.clone()
            y[:, 3:] = torch.rand(2, 3, 32, 32) * 255
            torch.testing.assert_close(module(x), module(y))
            torch.testing.assert_close(module(x), module.conv_rgb(x[:, :3]))

    def test_rejects_wrong_channel_count(self):
        with self.assertRaises(ValueError):
            RGBIRFusion(7, 16)
        with self.assertRaises(ValueError):
            RGBIRFusion(6, 16)(torch.rand(1, 7, 8, 8))

    def test_gate_is_local_and_per_channel(self):
        module = RGBIRFusion(6, 16, gate=True)
        x = torch.rand(1, 6, 32, 32)
        f_rgb, f_ir = module.conv_rgb(x[:, :3]), module.conv_ir(x[:, 3:])
        self.assertEqual(module.gate(torch.cat((f_rgb, f_ir), 1)).shape, f_rgb.shape)
        self.assertAlmostEqual(float(torch.sigmoid(module.gate.bias).mean()), float(torch.sigmoid(torch.tensor(2.0))), places=5)

    def test_infrared_changes_output_once_projection_is_nonzero(self):
        module = RGBIRFusion(6, 16).eval()
        torch.nn.init.normal_(module.proj.weight)
        x = torch.rand(1, 6, 32, 32)
        y = x.clone()
        y[:, 3:] += 0.5
        self.assertGreater(float((module(x) - module(y)).abs().max()), 1e-4)


class StemSwapTests(unittest.TestCase):
    def test_whole_model_matches_pretrained_rgb_at_initialisation(self):
        for gate in (False, True):
            base = rgb_model().eval()
            swapped = deepcopy(base)
            train_bt.build_ir_fusion_stem(swapped, gate=gate)
            swapped.eval()
            rgb = torch.rand(1, 3, 64, 64)
            ir = torch.rand(1, 3, 64, 64)
            bgr = rgb[:, [2, 1, 0]]  # the loader stores visible as BGR; the base stem expects the original order
            with torch.no_grad():
                expected = base(rgb)
                got = swapped(torch.cat((bgr, ir), 1))
            for a, b in zip(expected, got):
                torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)

    def test_yaml_roundtrip_builds_the_same_architecture(self):
        for gate in (False, True):
            model = rgb_model()
            train_bt.build_ir_fusion_stem(model, gate=gate)
            self.assertEqual(model.yaml["channels"], 6)
            rebuilt = DetectionModel(deepcopy(model.yaml), nc=12, ch=6, verbose=False)
            self.assertIsInstance(rebuilt.model[0], RGBIRFusion)
            self.assertEqual(rebuilt.model[0].gate is not None, gate)
            self.assertEqual(rebuilt.model[0].conv_rgb.conv.out_channels, model.model[0].conv_rgb.conv.out_channels)
            self.assertEqual([int(s) for s in rebuilt.stride], [8, 16, 32])

    def test_transfer_check_passes_and_only_new_stem_keys_are_unmatched_in_pretrained(self):
        model = rgb_model()
        train_bt.build_ir_fusion_stem(model, gate=True)
        train_bt.check_transfer(model, 12)

    def test_only_the_stem_differs_from_the_rgb_model(self):
        base = rgb_model()
        swapped = deepcopy(base)
        train_bt.build_ir_fusion_stem(swapped, gate=False)
        base_keys, new_keys = set(base.state_dict()), set(swapped.state_dict())
        changed = {k for k in base_keys ^ new_keys}
        self.assertTrue(all(k.startswith("model.0.") for k in changed))
        for key in base_keys & new_keys:
            if not key.startswith("model.0."):
                self.assertTrue(torch.equal(base.state_dict()[key], swapped.state_dict()[key]), key)


if __name__ == "__main__":
    unittest.main()
