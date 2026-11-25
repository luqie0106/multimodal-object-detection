"""Check R5-A modality layout and shared initialization without using a GPU."""

from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest

from r5a_train import CONFIG, align_resume_logs, inspect_resume_checkpoint, read_split, validate_resume_data


class SplitContractTests(unittest.TestCase):
    def test_scene_split_roles_cannot_overlap(self):
        splits = {
            role: [f"datasets/Train2000/visible/{i:04}.png" for i in rows]
            for role, rows in (("fit", range(1500)), ("select", range(1500, 1700)), ("evaluate", range(1700, 2000)))
        }
        groups = {f"{i:04}": i for i in range(2000)}
        manifest = {"splits": splits, "groups": groups, "status": "healthy"}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            path.write_text(json.dumps(manifest), encoding="utf-8")
            self.assertEqual(read_split(path), (splits, sha256(path.read_bytes()).hexdigest()))
            groups["1999"] = 1
            path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "shared scene group"):
                read_split(path)


class ResumeCheckpointTests(unittest.TestCase):
    def test_admission_requires_matching_full_state_and_original_schedule(self):
        import torch

        config = json.loads(CONFIG.read_bytes())
        experiment = config["experiments"]["A0"]
        recipe = config["training"]
        args = {"epochs": recipe["epochs"]}
        metadata = {"experiment": "A0", "seed": experiment["seed"], "config_sha256": "c" * 64,
                    "manifest_sha256": "d" * 64, "training": recipe, "configuration": experiment}
        checkpoint = {"epoch": 4, "ema": torch.nn.Linear(1, 1), "optimizer": {"state": {}, "param_groups": [{}]},
                      "scaler": {}, "train_args": args, "r5a_resume": metadata, "updates": 10,
                      "best_fitness": 0.5, "train_metrics": {"fitness": 0.5}}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "last.pt"
            torch.save(checkpoint, path)
            result = inspect_resume_checkpoint(path, experiment_id="A0", experiment=experiment,
                                               recipe=recipe, config_hash="c" * 64, split_hash="d" * 64)
            self.assertEqual(result["completed_epochs"], 5)
            with self.assertRaisesRegex(ValueError, "manifest_sha256"):
                inspect_resume_checkpoint(path, experiment_id="A0", experiment=experiment,
                                          recipe=recipe, config_hash="c" * 64, split_hash="x" * 64)
            checkpoint["train_args"]["epochs"] = recipe["epochs"] + 1
            torch.save(checkpoint, path)
            with self.assertRaisesRegex(ValueError, "original total epoch"):
                inspect_resume_checkpoint(path, experiment_id="A0", experiment=experiment,
                                          recipe=recipe, config_hash="c" * 64, split_hash="d" * 64)

    def test_best_repair_and_nonbest_compatibility(self):
        import torch
        from r5a_train import ensure_resume_best

        config = json.loads(CONFIG.read_bytes())
        experiment, recipe = config["experiments"]["A0"], config["training"]
        metadata = {"experiment": "A0", "seed": experiment["seed"], "config_sha256": "c" * 64,
                    "manifest_sha256": "d" * 64, "training": recipe, "configuration": experiment}

        def make_ckpt(epoch, best, fitness):
            return {"epoch": epoch, "ema": torch.nn.Linear(1, 1),
                    "optimizer": {"state": {}, "param_groups": [{}]}, "scaler": {},
                    "train_args": {"epochs": recipe["epochs"]}, "r5a_resume": metadata,
                    "updates": 10 + epoch, "best_fitness": best, "train_metrics": {"fitness": fitness}}

        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "weights"
            weights.mkdir()
            last, best = weights / "last.pt", weights / "best.pt"
            torch.save(make_ckpt(4, 0.7, 0.7), last)
            best.write_bytes(b"stale-or-partial")
            ensure_resume_best(last, experiment_id="A0", experiment=experiment, recipe=recipe,
                               config_hash="c" * 64, split_hash="d" * 64, restore=True)
            self.assertEqual(torch.load(best, map_location="cpu", weights_only=False)["epoch"], 4)

            torch.save(make_ckpt(5, 0.8, 0.7), last)
            torch.save(make_ckpt(3, 0.8, 0.8), best)
            ensure_resume_best(last, experiment_id="A0", experiment=experiment, recipe=recipe,
                               config_hash="c" * 64, split_hash="d" * 64, restore=False)
            best.unlink()
            with self.assertRaisesRegex(ValueError, "missing"):
                ensure_resume_best(last, experiment_id="A0", experiment=experiment, recipe=recipe,
                                   config_hash="c" * 64, split_hash="d" * 64, restore=False)

    def test_resume_reuses_validated_data_and_trims_uncommitted_epoch_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir, dataset = root / "run", root / "Train2000"
            (run_dir / "data").mkdir(parents=True)
            (dataset / "visible").mkdir(parents=True)
            (dataset / "labels").mkdir()
            for name in ("fit", "select"):
                (run_dir / f"{name}-source.txt").write_text(f"datasets/Train2000/visible/{name}.png\n")
                (dataset / "visible" / f"{name}.png").write_bytes(b"image")
                (dataset / "labels" / f"{name}.txt").write_text("0 0.5 0.5 0.1 0.1\n")
            train = (dataset / "visible" / "fit.png").as_posix()
            val = (dataset / "visible" / "select.png").as_posix()
            (run_dir / "data" / "train.txt").write_text(train + "\n")
            (run_dir / "data" / "val.txt").write_text(val + "\n")
            (run_dir / "data" / "data.yaml").write_text(json.dumps({
                "path": dataset.as_posix(), "train": (run_dir / "data" / "train.txt").as_posix(),
                "val": (run_dir / "data" / "val.txt").as_posix(),
                "names": __import__("e05_competition_eval").CLASSES,
            }))
            result = validate_resume_data(run_dir, dataset, {"fit": ["datasets/Train2000/visible/fit.png"],
                                                            "select": ["datasets/Train2000/visible/select.png"]}, "rgb")
            self.assertEqual(result, run_dir / "data" / "data.yaml")
            (run_dir / "results.csv").write_text("epoch,time,loss\n1,1,0.5\n2,2,0.4\n")
            (run_dir / "r5a_epochs.jsonl").write_text('{"epoch":1}\n{"epoch":2}\n')
            align_resume_logs(run_dir, 1)
            self.assertEqual((run_dir / "results.csv").read_text(), "epoch,time,loss\n1,1,0.5\n")
            self.assertEqual(json.loads((run_dir / "r5a_epochs.jsonl").read_text())["epoch"], 1)


class ModalityTests(unittest.TestCase):
    def test_subset_loaders_preserve_order_and_depth_encoding(self):
        import cv2
        import numpy as np
        from ultralytics.data.build import load_inference_source

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for band in ("visible", "infrared", "depth"):
                (root / band).mkdir()
            image = root / "visible" / "frame.png"
            cv2.imwrite(str(image), np.tile(np.array([11, 22, 33], dtype=np.uint8), (4, 6, 1)))
            cv2.imwrite(str(root / "infrared" / image.name), np.tile(np.array([44, 55, 66], dtype=np.uint8), (4, 6, 1)))
            cv2.imwrite(str(root / "depth" / image.name), np.full((4, 6), 256 * 77 + 255, dtype=np.uint16))
            for channels, expected in ((4, [11, 22, 33, 77]), (6, [11, 22, 33, 44, 55, 66]),
                                       (7, [11, 22, 33, 44, 55, 66, 77])):
                with self.subTest(channels=channels):
                    _, images, _ = next(iter(load_inference_source([image], channels=channels)))
                    self.assertEqual(images[0][0, 0].tolist(), expected)

    def test_pretrained_variants_share_weights_and_keep_auxiliary_zero(self):
        import torch
        from ultralytics import YOLO
        from r5a_train import initialize

        checkpoint = CONFIG.parent / "weights/pretrained/yolo11s.pt"
        if not checkpoint.is_file():
            self.skipTest("Local YOLO11s checkpoint is unavailable")
        torch.set_num_threads(min(torch.get_num_threads(), 4))
        source = YOLO(str(checkpoint)).model
        config = json.loads(CONFIG.read_bytes())["experiments"]
        baseline, audit = initialize(source, config["A0"])
        rgb = torch.rand((1, 3, 32, 32))
        baseline_stem = baseline.model[0].conv(rgb)
        for experiment, channels in (("A2", 6), ("A3", 4), ("A4", 7)):
            with self.subTest(experiment=experiment):
                model, variant = initialize(source, config[experiment])
                self.assertEqual(variant["shared_rgb_initial_sha256"], audit["shared_rgb_initial_sha256"])
                self.assertEqual(variant["channels"], channels)
                stem = model.model[0].conv
                self.assertEqual(torch.count_nonzero(stem.weight[:, 3:]).item(), 0)
                stacked = torch.cat((rgb[:, [2, 1, 0]], torch.rand((1, channels - 3, 32, 32))), dim=1)
                torch.testing.assert_close(stem(stacked), baseline_stem, rtol=1e-4, atol=2e-6)
        _, seed_one = initialize(source, config["A5"])
        self.assertNotEqual(seed_one["shared_rgb_initial_sha256"], audit["shared_rgb_initial_sha256"])


if __name__ == "__main__":
    unittest.main()
