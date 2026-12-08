"""CPU-only lifecycle contract tests for the R8 YOLO26 route."""
import hashlib
from copy import deepcopy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import r8_yolo26 as route


class CandidateTests(unittest.TestCase):
    def test_candidate_box_clips_and_maps_xyxy_to_normalized_xywh(self):
        box = route.candidate_box(2, [-0.2, 0.25, 0.8, 1.2], 0.75)
        self.assertEqual(box.category, 2)
        for got, expected in zip(box.xywh, (0.4, 0.625, 0.8, 0.75)):
            self.assertAlmostEqual(got, expected)
        self.assertIsNone(route.candidate_box(2, [0.7, 0.4, 0.2, 0.8], 0.5))

    def test_candidate_box_rejects_bad_class_or_nonfinite(self):
        with self.assertRaises(ValueError):
            route.candidate_box(len(route.CLASSES), [0, 0, 1, 1], 0.5)
        with self.assertRaises(ValueError):
            route.candidate_box(0, [0, 0, float("nan"), 1], 0.5)

    def test_weights_require_independently_registered_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "yolo26s.pt"
            weights.write_bytes(b"local test weights")
            actual = hashlib.sha256(weights.read_bytes()).hexdigest()
            args = SimpleNamespace(weights=weights, weights_sha256=actual)
            self.assertEqual(route.verify_weights(args), actual)
            args.weights_sha256 = "0" * 64
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                route.verify_weights(args)

    def test_config_must_match_entire_registered_fit(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            contract = {"schema": "r8-yolo26s-controlled-finetune-v1",
                        "initial_weights": "weights/pretrained/yolo26s.pt",
                        "weights_source": route.WEIGHTS_URL, "fit": deepcopy(route.FIT),
                        "selection": "last.pt at registered epoch 150; H600 validation diagnostic only"}
            path.write_text(json.dumps(contract))
            with patch.object(route, "CONFIG", path):
                self.assertEqual(route.validate_config(), route.sha_file(path))
                contract["fit"]["batch"] = 8
                path.write_text(json.dumps(contract))
                with self.assertRaisesRegex(ValueError, "registered training contract"):
                    route.validate_config()


class ResumeStateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.torch = torch

    def setUp(self):
        torch = self.torch
        self.ema = torch.nn.Linear(2, 2)
        parameter = torch.nn.Parameter(torch.ones(2))
        state = {"step": torch.tensor(1.0), "exp_avg": torch.ones(2), "exp_avg_sq": torch.ones(2)}
        self.ckpt = {
            "ema": self.ema,
            "optimizer": {"state": {0: state}, "param_groups": [{}]},
            "scaler": {"scale": 65536.0},
            "optimizer_updates": 10,
            "updates": 10,
            "e2e_progress": route.e2e_progress_at(1),
        }

    def test_progressive_loss_state_restores_the_next_epoch_values(self):
        criterion = SimpleNamespace(updates=0, o2m=0.8, o2o=0.2)
        saved = route.e2e_progress_at(1)
        route.restore_e2e_progress(criterion, saved, 1)
        self.assertEqual(criterion.updates, 1)
        self.assertAlmostEqual(criterion.o2m, saved["o2m"])
        self.assertAlmostEqual(criterion.o2o, saved["o2o"])
        with self.assertRaisesRegex(ValueError, "next epoch"):
            route.restore_e2e_progress(criterion, saved, 2)

    def test_resume_state_accepts_fp32_optimizer_moments(self):
        route.validate_resume_state(self.ckpt, 1, self.torch)

    def test_resume_state_rejects_low_precision_or_nonfinite_moments(self):
        moment = self.ckpt["optimizer"]["state"][0]["exp_avg"]
        self.ckpt["optimizer"]["state"][0]["exp_avg"] = moment.half()
        with self.assertRaisesRegex(ValueError, "low precision"):
            route.validate_resume_state(self.ckpt, 1, self.torch)
        self.ckpt["optimizer"]["state"][0]["exp_avg"] = moment
        self.ckpt["optimizer"]["state"][0]["exp_avg_sq"][0] = float("inf")
        with self.assertRaisesRegex(ValueError, "non-finite"):
            route.validate_resume_state(self.ckpt, 1, self.torch)

    def test_resume_state_rejects_stale_progressive_loss_state(self):
        self.ckpt["e2e_progress"] = route.e2e_progress_at(2)
        with self.assertRaisesRegex(ValueError, "progressive state"):
            route.validate_resume_state(self.ckpt, 1, self.torch)

    def test_yolo26_criterion_is_progressive_e2e_loss_on_cpu(self):
        from ultralytics.nn.tasks import DetectionModel
        from ultralytics.cfg import get_cfg
        model = DetectionModel("ultralytics/cfg/models/26/yolo26.yaml", ch=3, nc=12, verbose=False)
        model.args = get_cfg(overrides={"epochs": route.FIT["epochs"]})
        criterion = model.init_criterion()
        self.assertEqual(criterion.__class__.__name__, "E2ELoss")
        self.assertEqual(criterion.updates, 0)
        self.assertAlmostEqual(criterion.o2m, 0.8)
        self.assertAlmostEqual(criterion.o2o, 0.2)


class CriterionLifecycleTests(unittest.TestCase):
    """Regression for job 20261126-170549: Trainer._setup_train read model.criterion before it existed."""

    @staticmethod
    def build_model():
        from ultralytics.nn.tasks import DetectionModel
        from ultralytics.cfg import get_cfg
        model = DetectionModel("ultralytics/cfg/models/26/yolo26.yaml", ch=3, nc=12, verbose=False)
        model.args = get_cfg(overrides={"epochs": route.FIT["epochs"]})  # set by set_model_attributes in training
        return model

    def test_model_has_no_criterion_until_one_is_created(self):
        model = self.build_model()
        self.assertFalse(hasattr(model, "criterion"))
        with self.assertRaises(AttributeError):
            model.criterion

    def test_fresh_start_attaches_epoch_zero_e2e_loss(self):
        model = self.build_model()
        criterion = route.attach_e2e_criterion(model, None, 0)
        self.assertIs(model.criterion, criterion)
        self.assertEqual(criterion.__class__.__name__, "E2ELoss")
        self.assertEqual(criterion.updates, 0)
        self.assertAlmostEqual(criterion.o2m, 0.8)

    def test_resume_attaches_loss_at_saved_progressive_weights(self):
        model = self.build_model()
        saved = route.e2e_progress_at(2)
        criterion = route.attach_e2e_criterion(model, saved, 2)
        self.assertEqual(criterion.updates, 2)
        self.assertAlmostEqual(criterion.o2m, saved["o2m"])
        self.assertAlmostEqual(criterion.o2o, saved["o2o"])
        self.assertAlmostEqual(criterion.o2m + criterion.o2o, 1.0)

    def test_resume_rejects_progress_from_another_epoch_without_attaching(self):
        model = self.build_model()
        with self.assertRaisesRegex(ValueError, "next epoch"):
            route.attach_e2e_criterion(model, route.e2e_progress_at(1), 2)
        self.assertFalse(hasattr(model, "criterion"))

    def test_fresh_start_at_nonzero_epoch_is_rejected(self):
        model = self.build_model()
        with self.assertRaisesRegex(RuntimeError, "next training epoch"):
            route.attach_e2e_criterion(model, None, 1)
        self.assertFalse(hasattr(model, "criterion"))

    def test_existing_criterion_is_a_lifecycle_violation(self):
        model = self.build_model()
        route.attach_e2e_criterion(model, None, 0)
        with self.assertRaisesRegex(RuntimeError, "already has a criterion"):
            route.attach_e2e_criterion(model, None, 0)


if __name__ == "__main__":
    unittest.main()
