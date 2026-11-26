import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import sys
import unittest
from unittest.mock import Mock, patch

from e05_competition_eval import CLASSES
import r7_rtdetr
import r7_rtdetr_configured as configured


def write_config(path, *, batch=2, imgsz=896, workers=2, epochs=100, nbs=16):
    path.write_text(json.dumps({"schema": configured.SCHEMA, "batch": batch, "imgsz": imgsz,
                                "workers": workers, "epochs": epochs, "nbs": nbs}), encoding="utf-8")


class ConfigValidationTests(unittest.TestCase):
    def setUp(self):
        # configure() rewrites r7_rtdetr globals in place; restore them so other test modules see the baseline recipe.
        names = ("FIT", "EPOCHS", "SIZE", "PREDICT", "provenance")
        saved = {name: getattr(r7_rtdetr, name) for name in names}
        extras = {name: getattr(r7_rtdetr, name) for name in ("R7_CONFIG", "_r7_config_original_provenance")
                  if hasattr(r7_rtdetr, name)}

        def restore():
            for name, value in saved.items():
                setattr(r7_rtdetr, name, value)
            for name in ("R7_CONFIG", "_r7_config_original_provenance"):
                if name in extras:
                    setattr(r7_rtdetr, name, extras[name])
                elif hasattr(r7_rtdetr, name):
                    delattr(r7_rtdetr, name)
        self.addCleanup(restore)

    def test_config_bounds_and_defaults(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "config.json"
            write_config(path, batch=2, imgsz=896)
            recipe, digest = configured.load_config(path)
            self.assertEqual(recipe, {"batch": 2, "imgsz": 896, "workers": 2, "epochs": 100, "nbs": 16, "amp": False})
            path.write_text(json.dumps({"schema": configured.SCHEMA, "batch": 2, "imgsz": 1024, "workers": 2, "amp": True}))
            self.assertTrue(configured.load_config(path)[0]["amp"])
            path.write_text(json.dumps({"schema": configured.SCHEMA, "batch": 2, "imgsz": 1024, "workers": 2, "amp": "yes"}))
            with self.assertRaises(ValueError):
                configured.load_config(path)
            write_config(path, batch=2, imgsz=896)
            self.assertEqual(len(digest), 64)
            for values in ({"batch": 3}, {"imgsz": 1056}, {"workers": 9}, {"epochs": 99}, {"batch": 8, "nbs": 12}):
                write_config(path, **values)
                with self.assertRaises(ValueError):
                    configured.load_config(path)

    def test_main_dispatches_original_lifecycle_with_configured_fit(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "config.json"
            write_config(path)
            observed = {}
            with patch.object(r7_rtdetr, "fit", side_effect=lambda args, run: observed.update(
                    mode="fit", batch=r7_rtdetr.FIT["batch"], imgsz=r7_rtdetr.FIT["imgsz"],
                    workers=r7_rtdetr.FIT["workers"], epochs=r7_rtdetr.EPOCHS, predict=dict(r7_rtdetr.PREDICT))):
                configured.main(["--config", str(path), "fit", "--name", "configured-run"])
            self.assertEqual(observed["mode"], "fit")
            self.assertEqual((observed["batch"], observed["imgsz"], observed["workers"], observed["epochs"]),
                             (2, 896, 2, 100))
            self.assertEqual((observed["predict"]["imgsz"], observed["predict"]["batch"]), (896, 1))

    def test_inspection_accepts_matching_config_and_rejects_other_recipe(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            run = (root / "run").resolve()
            data = run / "data"
            (data / "data.yaml").parent.mkdir(parents=True)
            (data / "data.yaml").write_text("{}", encoding="utf-8")
            (data / "train.txt").write_text("\n".join(["x"] * 1400), encoding="utf-8")
            (data / "val.txt").write_text("\n".join(["x"] * 600), encoding="utf-8")
            weights = root / "weights.pt"
            weights.write_bytes(b"fixture weights")
            checkpoint_path = run / "weights/last.pt"
            checkpoint_path.parent.mkdir(parents=True)
            checkpoint_path.write_bytes(b"fixture checkpoint")
            results = run / "results.csv"
            with results.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(["epoch", "rtdetr/updates", "time"])
                writer.writerow([1, 10, 1.5])
            config = root / "config.json"
            write_config(config)
            configured.configure(config)
            args = SimpleNamespace(name="run", dataset=root, weights=weights)
            expected_identity = r7_rtdetr.provenance(args, run)
            train_args = {**r7_rtdetr.FIT, "save_dir": str(run), "data": str(data / "data.yaml")}
            checkpoint = {
                "train_args": train_args, "epoch": 0, "r7_rtdetr": expected_identity,
                "optimizer": {"state": {1: {"step": 1}}, "param_groups": [{"lr": .001}]},
                "scaler": None, "optimizer_updates": 10, "updates": 10,
                "ema": SimpleNamespace(state_dict=lambda: {}),
            }
            fake_torch = ModuleType("torch")
            fake_torch.load = Mock(return_value=checkpoint)
            with patch.dict(sys.modules, {"torch": fake_torch}), patch.object(r7_rtdetr, "verify_split"):
                result = r7_rtdetr.inspect_checkpoint(args, run)
                self.assertEqual(result["configuration"]["sha256"], configured.load_config(config)[1])
                write_config(config, batch=4, imgsz=960)
                configured.configure(config)
                with self.assertRaisesRegex(ValueError, "identity, epoch or recipe"):
                    r7_rtdetr.inspect_checkpoint(args, run)

    def test_collection_uses_configured_prediction_dimensions(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            config = root / "config.json"
            write_config(config, batch=4, imgsz=960)
            configured.configure(config)
            image = root / "frame.png"
            image.write_bytes(b"fixture")
            output = root / "export"
            checkpoint = {"completed_epochs": 100, "path": str(root / "last.pt"),
                          "checkpoint_sha256": "fixture"}
            result_box = SimpleNamespace(path=str(image), boxes=SimpleNamespace(
                cls=SimpleNamespace(tolist=lambda: [0.0]),
                xyxyn=SimpleNamespace(tolist=lambda: [[.1, .1, .5, .5]]),
                conf=SimpleNamespace(tolist=lambda: [.8])))
            model = SimpleNamespace(names=dict(enumerate(CLASSES)), predict=Mock(return_value=[result_box]))
            ultra = ModuleType("ultralytics")
            ultra.RTDETR = Mock(return_value=model)
            (root / "run").mkdir()
            (root / "run/r7_rtdetr_complete.json").write_text(json.dumps(checkpoint), encoding="utf-8")
            args = SimpleNamespace(dataset=root, test_dataset=root, scope="test", smoke_preview=False,
                                   output=output, stop_file=None)
            with patch.object(r7_rtdetr, "inspect_checkpoint", return_value=checkpoint), \
                 patch.object(r7_rtdetr, "inputs", return_value=([image], "image-hash")), \
                 patch.dict(sys.modules, {"ultralytics": ultra}):
                r7_rtdetr.collect(args, root / "run")
            report = json.loads((output / "report.json").read_bytes())
            self.assertEqual((report["prediction_options"]["imgsz"], report["prediction_options"]["batch"]), (960, 1))
            self.assertEqual(model.predict.call_args.kwargs["imgsz"], 960)

    def test_main_runs_full_configured_h600_validation(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            config = root / "config.json"
            write_config(config, batch=2, imgsz=960, workers=3)
            run = root / "run"
            data = run / "data"
            data.mkdir(parents=True)
            (data / "val.txt").write_text("\n".join(f"C:\\data\\frame{i:04}.png" for i in range(600)),
                                          encoding="utf-8")
            checkpoint = {"path": str(root / "last.pt"), "checkpoint_sha256": "last-hash",
                          "completed_epochs": 2}
            model = SimpleNamespace(
                names=dict(enumerate(CLASSES)), add_callback=Mock(),
                val=Mock(return_value=SimpleNamespace(results_dict={"metrics/mAP50-95(B)": .42})))
            ultra = ModuleType("ultralytics")
            ultra.RTDETR = Mock(return_value=model)
            output = root / "validation"
            with patch.object(r7_rtdetr, "TRAIN_PROJECT", root), \
                 patch.object(r7_rtdetr, "inspect_checkpoint", return_value=checkpoint), \
                 patch.dict(sys.modules, {"ultralytics": ultra}):
                configured.main(["--config", str(config), "validate", "--name", "run", "--output", str(output)])
            report = json.loads((output / "validation.json").read_bytes())
            self.assertEqual(report["validation_images"], 600)
            self.assertEqual((report["validation_options"]["imgsz"], report["validation_options"]["batch"],
                              report["validation_options"]["workers"]), (960, 1, 3))
            model.val.assert_called_once()
            self.assertEqual(model.val.call_args.kwargs["imgsz"], 960)
            self.assertEqual(model.val.call_args.kwargs["batch"], 1)
            self.assertEqual(model.val.call_args.kwargs["workers"], 3)


if __name__ == "__main__":
    unittest.main()
