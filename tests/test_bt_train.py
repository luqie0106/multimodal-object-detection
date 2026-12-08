from copy import deepcopy
from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import train_bt
from dataset_tools.make_rfs_list import repeat_counts
from dataset_tools.dataset_stats import percentiles

HAS_TORCH = find_spec("torch") is not None and find_spec("cv2") is not None and find_spec("numpy") is not None


def make_dataset(root, names, modalities):
    for name in names:
        for modality in (*modalities, "labels"):
            folder = root / modality
            folder.mkdir(parents=True, exist_ok=True)
            suffix = ".txt" if modality == "labels" else ".png"
            (folder / f"{name}{suffix}").write_bytes(b"x")


def write_split(directory, train, val):
    directory.mkdir()
    for name, lines in (("multimodal_train_70.txt", train), ("multimodal_val_30.txt", val)):
        (directory / name).write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")


def windows(name):
    return f"C:/Users/someone/projects/mmd/datasets/Train2000/visible/{name}.png"


class RebaseTests(unittest.TestCase):
    def test_rebase_maps_onto_the_local_dataset_and_rejects_foreign_paths(self):
        self.assertEqual(train_bt.rebase(windows("a_1"), Path("/data/Train2000")), "/data/Train2000/visible/a_1.png")
        with self.assertRaisesRegex(ValueError, "Train2000/visible"):
            train_bt.rebase("C:/elsewhere/a.png", Path("/data/Train2000"))

    def test_the_real_split_snapshot_matches_its_pinned_hashes(self):
        split = Path(__file__).resolve().parents[1] / ".e02-split"
        train_bt.verify_split(split)
        with TemporaryDirectory() as temp:
            copy = Path(temp) / "split"
            copy.mkdir()
            for name in train_bt.SPLIT_HASHES:
                (copy / name).write_bytes((split / name).read_bytes())
            (copy / "multimodal_val_30.txt").write_text("changed\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "differs from the fixed baseline"):
                train_bt.verify_split(copy)


class PrepareDataTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        root = Path(self.temp.name)
        self.dataset = root / "Train2000"
        self.run = root / "run"
        self.run.mkdir()
        self.split = root / "split"
        write_split(self.split, [windows("t1"), windows("t2")], [windows("v1")])
        self.hashes = train_bt.SPLIT_HASHES
        train_bt.SPLIT_HASHES = {
            name: sha256((self.split / name).read_bytes()).hexdigest()
            for name in ("multimodal_train_70.txt", "multimodal_val_30.txt")
        }
        self.addCleanup(setattr, train_bt, "SPLIT_HASHES", self.hashes)
        self.addCleanup(self.temp.cleanup)

    def test_rgbdt_writes_a_seven_channel_config_with_rgb_photometric_enabled(self):
        make_dataset(self.dataset, ["t1", "t2", "v1"], ("visible", "infrared", "depth"))
        data = json.loads(train_bt.prepare_data(self.run, self.dataset, self.split, "rgbdt").read_text())
        self.assertEqual((data["channels"], data["rgb_photometric"]), (7, True))
        self.assertEqual(data["names"][0], "person")
        self.assertEqual(len(data["names"]), 12)
        self.assertEqual(len((self.run / "data" / "train.txt").read_text().splitlines()), 2)
        self.assertEqual(len((self.run / "data" / "val.txt").read_text().splitlines()), 1)

    def test_rgb_needs_only_visible_and_keeps_the_native_three_channel_config(self):
        make_dataset(self.dataset, ["t1", "t2", "v1"], ("visible",))
        data = json.loads(train_bt.prepare_data(self.run, self.dataset, self.split, "rgb").read_text())
        self.assertNotIn("channels", data)
        self.assertNotIn("rgb_photometric", data)

    def test_rgbdt_requires_every_modality(self):
        make_dataset(self.dataset, ["t1", "t2", "v1"], ("visible", "infrared"))
        with self.assertRaisesRegex(FileNotFoundError, "depth"):
            train_bt.prepare_data(self.run, self.dataset, self.split, "rgbdt")

    def test_full_training_adds_the_holdout_and_a_replacement_list_is_used_as_given(self):
        make_dataset(self.dataset, ["t1", "t2", "v1"], ("visible",))
        train_bt.prepare_data(self.run, self.dataset, self.split, "rgb", full=True)
        self.assertEqual(len((self.run / "data" / "train.txt").read_text().splitlines()), 3)
        second = self.run.parent / "run2"
        second.mkdir()
        repeat = self.split / "repeat.txt"
        repeat.write_text(f"{windows('t1')}\n{windows('t1')}\n", encoding="utf-8")
        train_bt.prepare_data(second, self.dataset, self.split, "rgb", train_list=repeat)
        self.assertEqual(len((second / "data" / "train.txt").read_text().splitlines()), 2)

    def test_missing_label_is_fatal(self):
        make_dataset(self.dataset, ["t1", "t2", "v1"], ("visible",))
        (self.dataset / "labels" / "t2.txt").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "label"):
            train_bt.prepare_data(self.run, self.dataset, self.split, "rgb")


class OptimizerGuardTests(unittest.TestCase):
    def test_planned_runs_stay_on_adamw_and_a_long_repeat_list_is_rejected(self):
        train_bt.check_auto_optimizer(1400, 60, 4)  # 88 * 60 = 5280
        train_bt.check_auto_optimizer(2000, 60, 4)  # 125 * 60 = 7500
        with self.assertRaisesRegex(ValueError, "SGD"):
            train_bt.check_auto_optimizer(4000, 60, 4)  # 250 * 60 = 15000


class StatsTests(unittest.TestCase):
    def test_repeat_counts_repeat_only_images_with_rare_classes(self):
        classes = [{0}] * 90 + [{0, 7}] * 5 + [{7}] * 5  # class 7 appears in 10% of the images
        repeats = repeat_counts(classes, threshold=0.4)
        self.assertEqual(repeats[:90], [1] * 90)
        self.assertEqual(set(repeats[90:]), {2})  # sqrt(0.4 / 0.1) = 2
        self.assertEqual(repeat_counts([{0}, {1}], threshold=0.1), [1, 1])

    def test_percentiles(self):
        result = percentiles(list(range(1, 101)))
        self.assertEqual((result["min"], result["max"], result["p50"]), (1, 100, 50.5))


@unittest.skipUnless(HAS_TORCH, "torch, numpy and cv2 are not installed on this machine")
class TorchTests(unittest.TestCase):
    def test_full_checkpoint_can_resume_after_epoch_sixty_and_discards_uncommitted_row(self):
        import torch
        from ultralytics.utils.torch_utils import ModelEMA

        with TemporaryDirectory() as tmp:
            run = Path(tmp).resolve()
            data = run / "data"
            data.mkdir()
            for name in ("data.yaml", "train.txt", "val.txt"):
                (data / name).write_text(name + "\n")
            initial = run / "initial.pt"
            initial.write_bytes(b"initial")
            args = SimpleNamespace(weights=initial, name="r1-full", epochs=150, modality="rgb", imgsz=1280,
                                   batch=4, seed=0, dataset=run,
                                   split_dir=Path(__file__).resolve().parents[1] / ".e02-split")
            checkpoint_args = SimpleNamespace(
                epochs=150, imgsz=1280, batch=4, seed=0, nbs=16, workers=2, close_mosaic=10,
                amp=True, time=None, save=True, val=False, patience=0, fraction=1.0,
                save_dir=str(run), data=str(data / "data.yaml"), **train_bt.FIXED_ADAMW,
            )
            model = torch.nn.Linear(1, 1)
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.000625)
            model(torch.ones(1, 1)).sum().backward()
            optimizer.step()
            ema = ModelEMA(model, updates=999)
            last = run / "weights/last.pt"
            state = SimpleNamespace(epoch=60, best_fitness=0.0, ema=ema, optimizer=optimizer,
                                    scaler=SimpleNamespace(state_dict=lambda: {"scale": 65536.0}), args=checkpoint_args,
                                    metrics={}, fitness=None, read_results_csv=lambda: {}, wdir=last.parent, last=last)
            path = run / "results.csv"
            committed = "epoch,time,bt/optimizer_updates,bt/ema_updates\n" + "".join(f"{n},{n * 5},998,999\n" for n in range(1, 62))
            path.write_text(committed + "62,310,1004,1005\n")
            identity = train_bt.full_run_identity(run, args)
            train_bt.save_resumable_checkpoint(state, {"bt_full": identity, "optimizer_updates": 998})

            evidence = train_bt.inspect_full_checkpoint(run, args, repair_log=True)
            self.assertEqual((evidence["completed_epochs"], evidence["planned_epochs"]), (61, 150))
            self.assertEqual((evidence["optimizer_updates"], evidence["updates"]), (998, 999))
            self.assertEqual(evidence["elapsed_seconds"], 305.0)
            self.assertEqual(path.read_text(), committed)
            (data / "train.txt").write_text("changed\n")
            with self.assertRaisesRegex(ValueError, "data manifest"):
                train_bt.inspect_full_checkpoint(run, args)

    def test_resumable_checkpoint_keeps_fp32_optimizer_and_ema_precision(self):
        import torch
        from ultralytics.utils.torch_utils import ModelEMA

        with TemporaryDirectory() as tmp:
            run = Path(tmp).resolve()
            model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.BatchNorm1d(4))
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.000625)
            for parameter in model.parameters():
                parameter.grad = torch.full_like(parameter, 1e-4)  # 0.001 * g^2 = 1e-11 underflows in FP16
            optimizer.step()
            ema = ModelEMA(model, updates=999)
            ema.ema[1].running_var.fill_(1e5)  # beyond the FP16 maximum of 65504
            expected_moment = {k: v["exp_avg_sq"].clone() for k, v in optimizer.state_dict()["state"].items()}
            self.assertTrue(all((v > 0).all() for v in expected_moment.values()))
            last = run / "weights/last.pt"
            state = SimpleNamespace(epoch=0, best_fitness=0.0, ema=ema, optimizer=optimizer,
                                    scaler=SimpleNamespace(state_dict=lambda: {"scale": 65536.0}),
                                    args=SimpleNamespace(), metrics={}, fitness=None, read_results_csv=lambda: {},
                                    wdir=last.parent, last=last)
            train_bt.save_resumable_checkpoint(state, {})

            saved = torch.load(last, map_location="cpu", weights_only=False)
            for index, moment in expected_moment.items():
                restored = saved["optimizer"]["state"][index]
                self.assertEqual(restored["exp_avg_sq"].dtype, torch.float32)
                self.assertTrue(torch.equal(restored["exp_avg_sq"], moment))
                self.assertGreater(float(restored["exp_avg_sq"].min()), 0.0)
            ema_state = saved["ema"].state_dict()
            self.assertEqual(ema_state["1.running_var"].dtype, torch.float32)
            self.assertTrue(torch.isfinite(ema_state["1.running_var"]).all())
            self.assertTrue(torch.all(ema_state["1.running_var"] == 1e5))

            resumed = torch.optim.AdamW(model.parameters(), lr=0.000625)
            resumed.load_state_dict(saved["optimizer"])
            for index, moment in expected_moment.items():
                self.assertTrue(torch.equal(resumed.state_dict()["state"][index]["exp_avg_sq"], moment))

    def features(self, model, x):
        for layer in model.model[:3]:  # stem and first blocks; deep random features barely depend on the input
            x = layer(x)
        return x

    def build(self, nc=80):
        from ultralytics.nn.tasks import DetectionModel

        import torch

        torch.manual_seed(0)
        model = DetectionModel("yolo11s.yaml", ch=3, nc=nc, verbose=False)
        for module in model.modules():  # give batch norm non-trivial statistics
            if isinstance(module, torch.nn.BatchNorm2d):
                module.running_mean.normal_(0, 0.1)
                module.running_var.uniform_(0.5, 1.5)
        return model.eval()

    def test_inflated_model_equals_the_rgb_model_whatever_the_infrared_and_depth_values(self):
        import torch

        rgb = self.build()
        seven = deepcopy(rgb)
        train_bt.inflate_first_conv(seven)
        self.assertEqual(seven.model[0].conv.in_channels, 7)
        self.assertEqual(seven.yaml["channels"], 7)
        x = torch.rand(1, 3, 64, 64)
        data = torch.cat([x.flip(1), torch.rand(1, 4, 64, 64)], dim=1)  # loader order: B, G, R, IR x3, depth
        with torch.no_grad():
            expected = self.features(rgb, x)
            actual = self.features(seven, data)
        self.assertLess(((expected - actual).abs().max() / expected.abs().max()).item(), 1e-4)

    def test_a_wrong_channel_order_would_be_detected_by_the_equivalence_check(self):
        import torch

        rgb = self.build()
        seven = deepcopy(rgb)
        train_bt.inflate_first_conv(seven)
        x = torch.rand(1, 3, 64, 64)
        data = torch.cat([x, torch.rand(1, 4, 64, 64)], dim=1)  # RGB fed where BGR is expected
        with torch.no_grad():
            expected = self.features(rgb, x)
            actual = self.features(seven, data)
        self.assertGreater(((expected - actual).abs().max() / expected.abs().max()).item(), 1e-2)

    def test_transfer_check_accepts_only_the_class_output_mismatch(self):
        import torch

        seven = self.build()
        train_bt.inflate_first_conv(seven)
        train_bt.check_transfer(seven, 12)
        seven.model[2].cv1.conv.weight = torch.nn.Parameter(torch.zeros(3, 3, 1, 1))  # a backbone tensor of the wrong shape
        with self.assertRaisesRegex(RuntimeError, "do not match"):
            train_bt.check_transfer(seven, 12)

    def test_hsv_changes_only_the_first_three_channels(self):
        import numpy as np

        from ultralytics.data.augment import RandomHSV

        rng = np.random.default_rng(0)
        image = rng.integers(0, 256, (32, 32, 7), dtype=np.uint8)
        original = image.copy()
        np.random.seed(1)
        RandomHSV(0.015, 0.7, 0.4)({"img": image})
        self.assertTrue(np.array_equal(image[..., 3:], original[..., 3:]))
        self.assertFalse(np.array_equal(image[..., :3], original[..., :3]))
        three = original[..., :3].copy()
        np.random.seed(1)
        RandomHSV(0.015, 0.7, 0.4)({"img": three})
        self.assertTrue(np.array_equal(image[..., :3], three))  # same result as the unchanged three-channel path

    def test_rgb_photometric_is_opt_in(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        from ultralytics.data import dataset as module

        for data, expected in (({}, 0.0), ({"rgb_photometric": True}, 0.015)):
            hyp = SimpleNamespace(hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, mosaic=1.0, mixup=0.0, cutmix=0.0,
                                  mask_ratio=4, overlap_mask=True)
            fake = SimpleNamespace(augment=True, rect=False, data=data, imgsz=64, use_segments=False,
                                   use_keypoints=False, use_obb=False)
            with patch.object(module, "v8_transforms", return_value=module.Compose([])):
                module.YOLO3ModalDataset.build_transforms(fake, hyp)
            self.assertEqual(hyp.hsv_h, expected)


if __name__ == "__main__":
    unittest.main()
