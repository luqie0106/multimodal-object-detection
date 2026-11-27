import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import torch

from PIL import Image

import r11_ir


class R11IRTests(unittest.TestCase):
    def test_recipe_pins_rgb_bt1_args_and_resolved_auto_optimizer(self):
        self.assertEqual(r11_ir.validate_config(), r11_ir.sha_file(r11_ir.CONFIG))
        self.assertEqual(r11_ir.FIT["optimizer"], "auto")
        self.assertTrue(r11_ir.FIT["deterministic"])
        self.assertEqual(r11_ir.FIT["seed"], 0)
        self.assertEqual(r11_ir.RESOLVED_OPTIMIZER["name"], "AdamW")
        self.assertEqual(r11_ir.RESOLVED_OPTIMIZER["iterations"], 5280)

    def test_resolved_optimizer_is_checked_against_the_local_ultralytics_recipe(self):
        class AdamW:
            param_groups = [{"lr": 0.000625, "betas": (0.9, 0.999)}]

        trainer = SimpleNamespace(
            args=SimpleNamespace(optimizer="auto", lr0=0.01, momentum=0.937, warmup_bias_lr=0.0, nbs=16),
            optimizer=AdamW(), batch_size=4, epochs=60,
        )
        self.assertEqual(r11_ir._validate_resolved_optimizer(trainer), r11_ir.RESOLVED_OPTIMIZER)
        trainer.optimizer.param_groups[0]["lr"] = 0.01
        with self.assertRaisesRegex(RuntimeError, "Resolved optimizer differs"):
            r11_ir._validate_resolved_optimizer(trainer)

    def test_resume_checks_optimizer_initial_lr_after_scheduler_restore(self):
        class AdamW:
            param_groups = [{"lr": 0.0004, "initial_lr": 0.000625, "betas": (0.9, 0.999)}]

        trainer = SimpleNamespace(
            args=SimpleNamespace(optimizer="auto", lr0=0.01, momentum=0.937, warmup_bias_lr=0.0, nbs=16),
            optimizer=AdamW(), batch_size=4, epochs=60,
        )
        self.assertEqual(r11_ir._validate_resolved_optimizer(trainer, resumed=True), r11_ir.RESOLVED_OPTIMIZER)

    def test_formal_collection_uses_validated_best_checkpoint_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            (run / "weights").mkdir()
            checkpoint = {
                "r11_ir": {"run": "expected"}, "r11_optimizer": r11_ir.RESOLVED_OPTIMIZER,
                "epoch": 3, "ema": torch.nn.Linear(1, 1),
                "optimizer": {"state": {0: {"exp_avg": torch.ones(1, dtype=torch.float32)}},
                              "param_groups": [{}]},
                "scaler": {"scale": 65536.0},
            }
            torch.save(checkpoint, run / "weights/best.pt")
            with patch.object(r11_ir, "identity", return_value={"run": "expected"}), \
                    patch.object(r11_ir, "sha_file", return_value="best-sha"):
                result = r11_ir.inspect_best_checkpoint(SimpleNamespace(), run, {"completed_epochs": 5})
            self.assertEqual(result["checkpoint_sha256"], "best-sha")
            self.assertEqual(result["best_epoch"], 4)

    def test_formal_collect_reads_derived_ir_and_reports_best_checkpoint_hash(self):
        class Values:
            def __init__(self, values):
                self.values = values

            def tolist(self):
                return self.values

        class FakeModel:
            names = dict(enumerate(r11_ir.CLASSES))

            def __init__(self):
                self.paths = []

            def predict(self, source, **kwargs):
                self.paths.append(Path(source))
                result = SimpleNamespace(
                    path=source, orig_shape=(100, 200),
                    boxes=SimpleNamespace(cls=Values([1]), xyxy=Values([[20, 10, 60, 40]]),
                                          xyxyn=Values([[0.1, 0.1, 0.3, 0.4]]), conf=Values([0.8])),
                )
                return [result]

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run = root / "run"
            (run / "weights").mkdir(parents=True)
            complete = {"completed_epochs": 60, "checkpoint_sha256": "last-sha", "path": str(run / "weights/last.pt")}
            (run / "r11_ir_complete.json").write_text(json.dumps(complete))
            derived = root / "prepared" / "Train2000"
            images = [derived / "visible" / f"id{i:03}.png" for i in range(600)]
            model = FakeModel()
            args = SimpleNamespace(name="r11-test", dataset=derived, output=root / "candidates",
                                   smoke_preview=False, stop_file=None)
            best = {"path": str(run / "weights/best.pt"), "checkpoint_sha256": "best-sha", "best_epoch": 31}
            with patch.object(r11_ir, "inspect_checkpoint", return_value=complete), \
                    patch.object(r11_ir, "inspect_best_checkpoint", return_value=best), \
                    patch.object(r11_ir, "inputs", return_value=(images, "holdout-hash")) as inputs_mock, \
                    patch("ultralytics.YOLO", return_value=model) as yolo_mock:
                r11_ir.collect(args, run)
            inputs_mock.assert_called_once_with("holdout", derived)
            yolo_mock.assert_called_once_with(str(run / "weights/best.pt"))
            self.assertEqual(model.paths, images)
            report = json.loads((args.output / "report.json").read_text())
            self.assertEqual(report["checkpoint_sha256"], "best-sha")
            self.assertEqual(report["last_checkpoint_sha256"], "last-sha")
            self.assertEqual(report["checkpoint_epoch"], 31)
            self.assertEqual(report["images"], 600)
            self.assertEqual(report["image_stems"], [p.stem for p in images])

    def test_preparation_copies_exact_rgb_jpegs_and_labels_from_zip(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "Train2000.zip"
            split = root / "split"
            split.mkdir()
            (split / "multimodal_train_70.txt").write_text("train\n")
            (split / "multimodal_val_30.txt").write_text("val\n")
            image_bytes = {}
            with ZipFile(source, "w") as archive:
                for name, color, fmt in (("00000004.jpg", (14, 85, 191), "JPEG"),
                                         ("00000008.png", (90, 3, 22), "PNG")):
                    temp_img = root / name
                    Image.new("RGB", (8, 4), color).save(temp_img, format=fmt, quality=91)
                    data = temp_img.read_bytes()
                    image_bytes[name] = data
                    archive.writestr(f"infrared/{name}", data)
                    archive.writestr(f"labels/{Path(name).stem}.txt", "0 0.5 0.5 0.1 0.2\n")
            train = [r11_ir.PureWindowsPath(r"D:\\mmd\\datasets\\Train2000\\visible\\00000004.jpg").as_posix()]
            val = [r11_ir.PureWindowsPath(r"D:\\mmd\\datasets\\Train2000\\visible\\00000008.png").as_posix()]
            with patch.object(r11_ir, "_split_names", return_value=({"train": train, "val": val},
                                                                      ["00000004.jpg"], ["00000008.png"])):
                output = root / "derived" / "Train2000"
                record = r11_ir.prepare_ir_dataset(source, output, split)
                self.assertEqual((output / "visible/00000004.jpg").read_bytes(), image_bytes["00000004.jpg"])
                self.assertEqual((output / "visible/00000008.png").read_bytes(), image_bytes["00000008.png"])
                self.assertEqual((output / "labels/00000004.txt").read_text(), "0 0.5 0.5 0.1 0.2\n")
                self.assertEqual(record["conversion"], "none; exact PNG/JPEG byte copy; Ultralytics decodes source to 3-channel model input")
                self.assertEqual(record["ir_metadata"]["modes"], {"RGB": 2})
                self.assertEqual(record["ir_metadata"]["sample_precision_bits"], {"8": 2})
                self.assertEqual(record["ir_metadata"]["formats"], {"JPEG": 1, "PNG": 1})
                self.assertEqual(r11_ir.prepare_ir_dataset(source, output, split), record)

    def test_preparation_rejects_non_image_instead_of_guessing_a_conversion(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, split = root / "Train2000.zip", root / "split"
            split.mkdir()
            (split / "multimodal_train_70.txt").write_text("train\n")
            (split / "multimodal_val_30.txt").write_text("val\n")
            with ZipFile(source, "w") as archive:
                archive.writestr("infrared/00000004.png", b"not-an-image")
                archive.writestr("labels/00000004.txt", "")
                archive.writestr("infrared/00000008.jpg", b"not-an-image")
                archive.writestr("labels/00000008.txt", "")
            with patch.object(r11_ir, "_split_names", return_value=({}, ["00000004.png"], ["00000008.jpg"])):
                with self.assertRaisesRegex(ValueError, "not PNG/JPEG"):
                    r11_ir.prepare_ir_dataset(source, root / "derived", split)


if __name__ == "__main__":
    unittest.main()
