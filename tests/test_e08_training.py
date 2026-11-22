import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

import e08_inference_eval as evaluation
import train_yolo_3modal as training
from e05_competition_eval import Box
from ultralytics.cfg import get_cfg
from ultralytics.models.yolo.detect.train import DetectionTrainer
from ultralytics.utils import YAML


class E08TrainingTests(unittest.TestCase):
    def test_only_formal_parameter_change_from_e04_is_imgsz(self):
        with TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            data = root / "data" / "multimodal_70_30.yaml"
            data.parent.mkdir()
            data.touch()
            model = MagicMock()
            model_path = root / training.MODEL_CONFIG.name
            model_path.write_bytes(training.MODEL_CONFIG.read_bytes())
            with (
                patch.object(training, "TRAIN_PROJECT", root),
                patch.object(training, "MODEL_CONFIG", model_path),
                patch.object(training, "YOLO", return_value=model),
                patch.object(training, "prepare_e08_data", return_value=data),
                patch.object(training.torch.cuda, "is_available", return_value=True),
            ):
                observed = {}
                for experiment, smoke in (
                    ("e03", False), ("e04", False), ("e08", False), ("e08", True), ("e08-b4", False)
                ):
                    name = training.EXPERIMENTS[experiment][0] + ("-smoke" if smoke else "")
                    destination = root / name
                    destination.mkdir()
                    if experiment in ("e03", "e04"):
                        (destination / "data").mkdir()
                        (destination / "data" / data.name).touch()
                    training.main(experiment=experiment, run_dir=destination, smoke=smoke)
                    config = model.train.call_args.kwargs.copy()
                    self.assertEqual(config.pop("name"), name)
                    config.pop("data")
                    observed[experiment, smoke] = config

            e04 = observed["e04", False]
            self.assertEqual(observed["e03", False], {**e04, "epochs": 150, "nbs": 64})
            e08 = observed["e08", False]
            self.assertEqual(e08, {**e04, "imgsz": 1280})
            self.assertEqual(observed["e08", True], e08)
            self.assertEqual(observed["e08-b4", False], {**e08, "batch": 4})
            with self.assertRaisesRegex(ValueError, "Smoke mode"):
                training.main(experiment="e08-b4", smoke=True)
            snapshot = training.TRAIN_PROJECT / training.EXPERIMENTS["e04"][0]
            baseline = YAML.load(snapshot / "args.yaml")
            ignored = {"project", "name", "data", "model", "task", "mode", "save_dir", "imgsz"}
            effective = vars(get_cfg(overrides=e08))
            self.assertEqual(
                {key: value for key, value in effective.items() if key in baseline and key not in ignored},
                {key: value for key, value in baseline.items() if key in effective and key not in ignored},
            )

    def test_real_optimizer_builder_agrees_with_e04(self):
        net = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.BatchNorm1d(2))
        loader = MagicMock()
        loader.__len__.return_value = 175
        loader.dataset = [{}] * 1400
        val_loader = SimpleNamespace(dataset=MagicMock())
        val_loader.dataset.__len__.return_value = 600
        val_loader.dataset.labels = [{"cls": range(4027)}]
        args = get_cfg(overrides={"imgsz": 1280, "nbs": 16})
        state = SimpleNamespace(
            args=args, data={"nc": 12}, accumulate=2, train_loader=loader, test_loader=val_loader,
            amp=True, batch_size=8, epochs=100, device=torch.device("cuda"),
            model=SimpleNamespace(parameters=lambda: [SimpleNamespace(numel=lambda: 2_600_196)]),
        )
        state.optimizer = DetectionTrainer.build_optimizer(state, net, iterations=8800, decay=0.0005)
        scheduler = torch.optim.lr_scheduler.LambdaLR(state.optimizer, lr_lambda=lambda _: 1)
        self.assertEqual(scheduler.base_lrs, [0.000625] * 3)
        with (
            patch.object(training.torch.cuda, "get_device_name", return_value="test GPU"),
            patch.object(training.torch.cuda, "reset_peak_memory_stats"),
            redirect_stdout(StringIO()),
        ):
            training.check_e08_start(state)
            state.optimizer.param_groups[0]["initial_lr"] = 0.01
            with self.assertRaisesRegex(RuntimeError, "optimizer"):
                training.check_e08_start(state)

    def test_batch4_trainer_pipeline_and_post_warmup_reporting(self):
        state = object.__new__(DetectionTrainer)
        state.args = get_cfg(overrides={"imgsz": 1280, "nbs": 16, "batch": 4, "epochs": 100})
        state.batch_size, state.world_size, state.epochs = 4, 1, 100
        state.data = {"train": "train.txt", "val": "val.txt", "nc": 12}
        state.model = torch.nn.Linear(2, 2)
        loader = MagicMock()
        loader.__len__.return_value = 350
        loader.dataset = range(1400)
        validation = MagicMock()
        validation.dataset.__len__.return_value = 600
        validation.dataset.labels = [{"cls": range(4027)}]
        state.get_dataloader = MagicMock(side_effect=[loader, validation])
        state._build_train_pipeline()
        self.assertEqual([call.kwargs["batch_size"] for call in state.get_dataloader.call_args_list], [4, 8])
        self.assertEqual(state.accumulate, 4)
        self.assertEqual(state.scheduler.base_lrs, [0.000625] * 3)
        self.assertAlmostEqual(state.lf(6), 0.9406)
        state.model = SimpleNamespace(parameters=lambda: [SimpleNamespace(numel=lambda: 2_600_196)])
        state.device, state.amp = torch.device("cuda"), True
        state.validator = SimpleNamespace(training=True)
        state.epoch, state.epoch_time, state.stop = 5, 30.0, False
        with (
            patch.object(training.torch.cuda, "get_device_name", return_value="test GPU"),
            patch.object(training.torch.cuda, "reset_peak_memory_stats"),
            patch.object(training.torch.cuda, "max_memory_allocated", return_value=2**20),
            patch.object(training.torch.cuda, "max_memory_reserved", return_value=2**21),
            redirect_stdout(StringIO()) as log,
        ):
            training.check_e08_start(state, batch=4)
            training.report_e08_b4_epoch(state)
        self.assertIn("warmup_batches=1050, auto_iterations=8800, batch=4, accumulate=4", log.getvalue())
        self.assertIn("E08 b4 epoch=6, elapsed=30.00s, batch=4, accumulate=4", log.getvalue())
        self.assertFalse(state.stop)

    def test_smoke_stops_after_completed_epoch_and_fails_fast(self):
        state = SimpleNamespace(epoch=0, epoch_time=20.0, stop=False, device="cuda", _oom_retries=0)
        training.disable_e08_oom_retry(state)
        self.assertEqual(state._oom_retries, 3)
        with (
            patch.object(training.torch.cuda, "max_memory_allocated", return_value=2**20),
            patch.object(training.torch.cuda, "max_memory_reserved", return_value=2**21),
            redirect_stdout(StringIO()) as log,
        ):
            training.finish_e08_epoch(state, smoke=True)
        self.assertTrue(state.stop)
        self.assertIn("elapsed=20.00s, peak_allocated=1.0 MiB, peak_reserved=2.0 MiB", log.getvalue())
        state.loss = torch.tensor(float("nan"))
        with self.assertRaises(FloatingPointError):
            training.check_e08_batch(state)
        with self.assertRaises(FloatingPointError):
            training.check_e08_validation(SimpleNamespace(training=True, loss=state.loss))

    def test_competition_filter_and_scale_metrics(self):
        small = Box(0, (0.1, 0.1, 0.02, 0.02), 0.9)
        medium = Box(1, (0.5, 0.5, 0.06, 0.06), 0.8)
        large = Box(2, (0.8, 0.8, 0.15, 0.15), evaluation.CUTOFF)
        self.assertEqual(evaluation.submitted([medium, large, small]), [small, medium])
        self.assertEqual(len(evaluation.submitted([small] * 101)), 100)
        report = evaluation.size_errors({"frame": [small, medium, large]}, {"frame": [small]}, {"frame": (1000, 1000)})
        self.assertEqual(report["small"]["hit75"], 1)
        self.assertEqual(report["medium"]["miss"], 1)
        self.assertEqual(report["large"]["gt_count"], 1)
