import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from e05_competition_eval import CLASSES
from r7_rtdetr import candidate_box, collect


class CandidateExportTests(unittest.TestCase):
    def test_border_box_is_clipped_in_original_normalized_coordinates(self):
        box = candidate_box(3, (-0.25, 0.25, 0.75, 1.25), 0.9)
        self.assertEqual(box.xywh, (0.375, 0.625, 0.75, 0.75))
        self.assertIsNone(candidate_box(0, (1.1, 0.2, 1.2, 0.5), 0.9))

    def test_resume_preview_exports_exact_stems_and_reuses_completed_cache(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            images = [root / "visible" / f"frame{i:04}.png" for i in range(600)]
            args = SimpleNamespace(dataset=root, scope="holdout", smoke_preview=True, output=root / "preview",
                                   stop_file=None)
            checkpoint = {"completed_epochs": 2, "path": str(root / "last.pt"), "checkpoint_sha256": "checkpoint"}
            model = Mock()
            model.names = dict(enumerate(CLASSES))
            boxes = Mock()
            boxes.cls.tolist.return_value = [0.0]
            boxes.xyxyn.tolist.return_value = [[-0.1, 0.1, 0.9, 1.1]]
            boxes.conf.tolist.return_value = [0.8]
            model.predict.side_effect = lambda path, **_: [SimpleNamespace(path=path, boxes=boxes)]

            ultralytics = ModuleType("ultralytics")
            ultralytics.__path__ = []
            ultralytics.RTDETR = Mock(return_value=model)
            with patch("r7_rtdetr.inspect_checkpoint", return_value=checkpoint), \
                 patch("r7_rtdetr.inputs", return_value=(images, "full-hash")), \
                 patch.dict("sys.modules", {"ultralytics": ultralytics}):
                collect(args, root)
                collect(args, root)

            report = json.loads((args.output / "report.json").read_bytes())
            self.assertEqual(report["image_stems"], [image.stem for image in images[::25]])
            self.assertEqual((report["images"], report["scope"], report["preview"]), (24, "holdout", True))
            self.assertEqual(model.predict.call_count, 24)

class FitLifecycleTests(unittest.TestCase):
    def test_fit_interrupt_resume_and_complete_through_normal_entry(self):
        import sys
        import r7_rtdetr

        with TemporaryDirectory() as temp:
            root = Path(temp)
            run = root / "runs" / "rtdetr-lifecycle"
            data = root / "dataset"
            data.mkdir()
            weights = root / "rtdetr-l.pt"
            weights.write_bytes(b"local official-weight fixture")
            latest = {"completed_epochs": 0, "updates": 0, "optimizer_updates": 0, "elapsed_seconds": 0.0}
            starts = []
            checkpoint = None

            class FakeTrainerBase:
                def __init__(self, overrides, _callbacks):
                    defaults = {**r7_rtdetr.FIT, "time": None, "resume": False, "data": str(run / "data/data.yaml"),
                                "save_dir": str(run), "name": run.name}
                    defaults.update(overrides)
                    self.args = SimpleNamespace(**defaults)
                    self.callbacks = {key: list(value) for key, value in _callbacks.items()}
                    self.start_epoch = latest["completed_epochs"] if self.args.resume else 0
                    self.epochs = 100
                    self.batch_size = 1
                    self.scaler = SimpleNamespace(is_enabled=lambda: False)
                    self.optimizer = SimpleNamespace(param_groups=[{"lr": 0.001}], state={"step": 1})
                    self.scheduler = SimpleNamespace(last_epoch=self.start_epoch - 1)
                    self.ema = SimpleNamespace(updates=latest["updates"])
                    self.train_time_start = 0.0
                    self.epoch = self.start_epoch
                    self.epoch_time = 1.0
                    self.device = "cpu"
                    self.stop = False

                def _setup_train(self):
                    return None

                def add_callback(self, event, callback):
                    self.callbacks.setdefault(event, []).append(callback)

                def run_callbacks(self, event):
                    for callback in self.callbacks.get(event, []):
                        callback(self)

                def save_metrics(self, metrics):
                    return None

            class FakeRTDETR:
                def __init__(self, model_path):
                    self.model_path = str(model_path)
                    self.ckpt = {"license": "AGPL-3.0", "version": "test-fixture"}
                    self.model = FakeLegacyRTDETRModel()
                    self.names = dict(enumerate(list(CLASSES) + [f"extra-{i}" for i in range(80 - len(CLASSES))]))
                    self.callbacks = {}
                    self.overrides = {}
                    if self.model_path != str(weights):
                        self.overrides = {**r7_rtdetr.FIT, "time": None, "data": str(run / "data/data.yaml"),
                                          "save_dir": str(run), "name": run.name}

                def add_callback(self, event, callback):
                    self.callbacks.setdefault(event, []).append(callback)

                def train(self, trainer, **kwargs):
                    starts.append({"model": self.model_path, "resume": bool(kwargs.get("resume")), "kwargs": kwargs})
                    overrides = {**self.overrides, **kwargs}
                    instance = trainer(overrides=overrides, _callbacks=self.callbacks)
                    instance._setup_train()
                    instance.run_callbacks("on_train_start")
                    for epoch in range(instance.start_epoch, instance.epochs):
                        instance.epoch = epoch
                        instance.ema.updates += 2
                        instance.optimizer.state = {"step": epoch + 1}
                        instance.save_metrics({"time": epoch + 1})
                        instance.save_model()
                        instance.run_callbacks("on_fit_epoch_end")
                    return None

            class FakeRTDETRDecoder:
                pass

            class FakeLegacyRTDETRModel:
                def modules(self):
                    return (self, FakeRTDETRDecoder())

            class FakeCudaOOM(Exception):
                pass

            def fake_module(name, *, package=False, **attributes):
                result = ModuleType(name)
                if package:
                    result.__path__ = []
                for key, value in attributes.items():
                    setattr(result, key, value)
                return result

            fake_torch = fake_module("torch", cuda=SimpleNamespace(is_available=lambda: True, max_memory_reserved=lambda _device: 0,
                                                                      OutOfMemoryError=FakeCudaOOM))
            mock_modules = {
                "torch": fake_torch,
                "ultralytics": fake_module("ultralytics", package=True, RTDETR=FakeRTDETR),
                "ultralytics.nn": fake_module("ultralytics.nn", package=True),
                "ultralytics.nn.modules": fake_module("ultralytics.nn.modules", RTDETRDecoder=FakeRTDETRDecoder),
                "ultralytics.models": fake_module("ultralytics.models", package=True),
                "ultralytics.models.rtdetr": fake_module("ultralytics.models.rtdetr", package=True),
                "ultralytics.models.rtdetr.train": fake_module("ultralytics.models.rtdetr.train", RTDETRTrainer=FakeTrainerBase),
            }

            def fake_prepare_data(run_dir, *_args):
                (run_dir / "data").mkdir(parents=True)
                (run_dir / "data" / "data.yaml").write_text("{}", encoding="utf-8")
                for split in ("train", "val"):
                    (run_dir / "data" / f"{split}.txt").write_text("fixture\n", encoding="utf-8")

            def fake_provenance(args, _run):
                return {"run": args.name, "planned_epochs": 100, "train_images": 1400,
                        "validation_images": 600, "initial_weights_sha256": "fixture-sha"}

            def fake_save(trainer, metadata):
                latest.update(completed_epochs=trainer.epoch + 1, updates=trainer.ema.updates,
                              optimizer_updates=trainer.ema.updates, elapsed_seconds=float(trainer.epoch + 1),
                              lrs=[group["lr"] for group in trainer.optimizer.param_groups],
                              path=str(run / "weights/last.pt"), checkpoint_sha256=f"epoch-{trainer.epoch + 1}")
                latest.update(metadata)

            def fake_inspect(_args, _run, *, repair_log=False, complete=False):
                self.assertEqual(complete, latest["completed_epochs"] == 100)
                return dict(latest)

            with patch.dict(sys.modules, mock_modules), \
                 patch.object(r7_rtdetr, "prepare_data", side_effect=fake_prepare_data), \
                 patch.object(r7_rtdetr, "provenance", side_effect=fake_provenance), \
                 patch.object(r7_rtdetr, "verify_split"), \
                 patch.object(r7_rtdetr, "save_resumable_checkpoint", side_effect=fake_save), \
                 patch.object(r7_rtdetr, "inspect_checkpoint", side_effect=fake_inspect):
                for epoch, resume in ((1, False), (2, True)):
                    args = SimpleNamespace(name=run.name, dataset=data, weights=weights, stop_file=None,
                                           resume=resume, interrupt_after_epoch=epoch)
                    with self.assertRaisesRegex(SystemExit, "75"):
                        r7_rtdetr.fit(args, run)
                args = SimpleNamespace(name=run.name, dataset=data, weights=weights, stop_file=None,
                                       resume=True, interrupt_after_epoch=None)
                r7_rtdetr.fit(args, run)

            self.assertEqual([start["resume"] for start in starts], [False, True, True])
            self.assertEqual(latest["completed_epochs"], 100)
            self.assertEqual(json.loads((run / "r7_rtdetr_complete.json").read_text())["completed_epochs"], 100)

    def test_initialization_uses_existing_local_official_weights(self):
        import sys
        import r7_rtdetr

        class Decoder:
            pass

        class ModelBody:
            def modules(self):
                return (self, Decoder())

        class Model:
            def __init__(self, path):
                self.path = path
                self.model = ModelBody()
                self.names = {index: f"class-{index}" for index in range(80)}

        with TemporaryDirectory() as temp:
            weights = Path(temp) / "rtdetr-l.pt"
            weights.write_bytes(b"fixture")
            def fake_module(name, *, package=False, **attributes):
                result = ModuleType(name)
                if package:
                    result.__path__ = []
                for key, value in attributes.items():
                    setattr(result, key, value)
                return result

            modules = {"ultralytics": fake_module("ultralytics", package=True, RTDETR=Model),
                       "ultralytics.nn": fake_module("ultralytics.nn", package=True),
                       "ultralytics.nn.modules": fake_module("ultralytics.nn.modules", RTDETRDecoder=Decoder)}
            with patch.dict(sys.modules, modules):
                model = r7_rtdetr.initialize(weights)
            self.assertEqual(model.path, str(weights.resolve()))
            with self.assertRaises(FileNotFoundError):
                r7_rtdetr.initialize(weights.with_name("missing.pt"))
