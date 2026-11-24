"""CPU checks for R4-B geometry and the frozen Test1000 packaging path."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import r4b_collect_candidates as r4b
from e05_competition_eval import Box, CLASSES, write_json
from make_results_zip import check_archive, horizontal_flip_predictor
from r3_long_eval import configurations, digest, save_candidates


class R4BTests(unittest.TestCase):
    def test_tile_grid_and_coordinate_mapping(self):
        grid = r4b.tiles(1920, 1080, 2)
        first, core = grid[0]
        self.assertEqual(len(grid), 4)
        self.assertEqual(grid[-1][0][2:], (1920, 1080))
        self.assertLess(grid[1][0][0], first[2])
        self.assertEqual(core[2], grid[1][1][0])
        self.assertEqual(len(r4b.tiles(640, 360, 3)), 9)
        mapped, distances = r4b.map_tile_box(Box(2, (0.5, 0.5, 0.4, 0.4)), first, core, 1920, 1080)
        self.assertAlmostEqual(mapped.xywh[0], first[2] / 2 / 1920)
        self.assertAlmostEqual(mapped.xywh[2], first[2] * 0.4 / 1920)
        self.assertEqual(len(distances), 4)
        self.assertEqual(r4b.map_tile_box(Box(2, (0.975, 0.5, 0.05, 0.2)), first, core, 1920, 1080),
                         (None, "seam"))
        mapped, _ = r4b.map_tile_box(Box(2, (0.025, 0.5, 0.05, 0.2)), first, core, 1920, 1080)
        self.assertAlmostEqual(mapped.xyxy[0], 0.0)

    def test_flip_undoes_original_image_coordinates(self):
        import numpy as np
        import torch

        cls = horizontal_flip_predictor()
        predictor = cls.__new__(cls)
        predictor.model = SimpleNamespace(names=dict(enumerate(CLASSES)))
        result = predictor.construct_result(torch.tensor([[4., 8., 12., 16., 0.9, 2.]]),
                                            torch.zeros((1, 3, 32, 64)),
                                            np.zeros((32, 64, 3), dtype=np.uint8), "sample.png")
        self.assertEqual(result.boxes.xyxy.tolist(), [[52., 8., 60., 16.]])

    def test_tile_nms_is_class_aware(self):
        self.assertEqual(r4b.tile_nms([
            Box(1, (0.5, 0.5, 0.2, 0.2), 0.9),
            Box(1, (0.5, 0.5, 0.2, 0.2), 0.8),
            Box(2, (0.5, 0.5, 0.2, 0.2), 0.7),
        ]), [0, 2])

    def test_tile_channel_records_budget_and_reuses_committed_cache(self):
        import numpy as np
        import torch

        checkpoint = Path("unused.pt")
        images = [Path("visible/one.png")]
        result = SimpleNamespace(
            speed={"inference": 5.0},
            boxes=SimpleNamespace(cls=np.array([2]), xywhn=np.array([[0.5, 0.5, 0.2, 0.2]]),
                                  conf=np.array([0.9])),
        )
        detector = Mock()
        detector.task = "detect"
        detector.names = dict(enumerate(CLASSES))
        detector.model = SimpleNamespace(yaml={"channels": 3}, stride=torch.tensor([32]))

        def predict(_source, *, predictor, **_kwargs):
            predictor.__new__(predictor).preprocess([])
            return [result]

        detector.predict.side_effect = predict
        channel = "r1_tiles_2x2"
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            with patch.object(r4b, "inputs", return_value=(images, "fixed")), \
                    patch.object(r4b, "checked_weight", return_value=checkpoint), \
                    patch("ultralytics.YOLO", return_value=detector), \
                    patch("ultralytics.models.yolo.detect.DetectionPredictor.preprocess",
                          return_value=np.empty((1, 3, 416, 704))), \
                    patch("ultralytics.utils.patches.imread", return_value=np.empty((1080, 1920, 3))), \
                    patch.object(torch.cuda, "init"), patch.object(torch.cuda, "reset_peak_memory_stats"), \
                    patch.object(torch.cuda, "mem_get_info", return_value=(7000, 8000)), \
                    patch.object(torch.cuda, "max_memory_allocated", return_value=1000), \
                    patch.object(torch.cuda, "max_memory_reserved", return_value=2000):
                r4b.collect_channel("holdout", channel, Path("."), output, "0", None)
                r4b.collect_channel("holdout", channel, Path("."), output, "0", None)
            expected = r4b.metadata("holdout", channel, images, "fixed")
            record, rows = r4b.load_cached(output / "candidates", expected, load_rows=True)
            self.assertEqual(detector.predict.call_count, 4)
            self.assertEqual(len(rows["one"]), 4)
            self.assertEqual(record["metrics"]["input_pixels"], 4 * 416 * 704)
            self.assertAlmostEqual(record["metrics"]["gpu_inference_seconds"], 0.020)
            self.assertEqual(record["metrics"]["peak_reserved_bytes"], 2000)

    def test_soup_metadata_checks_frozen_parent_ids(self):
        name = "soup_r0_r1"
        channel = r4b.HOLDOUT_CHANNELS[f"{name}_1024"]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            soups = output / "soups"
            soups.mkdir()
            checkpoint = soups / f"{name}.pt"
            checkpoint.write_bytes(b"mock soup")
            record = {
                "soup": name, "weights": [0.5, 0.5], "initialization_sha256": r4b.SOUP_INITIALIZATION_SHA256,
                "parents": {parent: r4b.WEIGHTS[parent][1] for parent in r4b.SOUP_PARENTS[name]},
                "checkpoint_sha256": digest(checkpoint),
            }
            manifest = checkpoint.with_suffix(".json")
            write_json(manifest, record)
            self.assertEqual(r4b.checked_weight(channel, output), checkpoint)
            record["parents"]["r1"] = "different"
            write_json(manifest, record)
            with self.assertRaises(ValueError):
                r4b.checked_weight(channel, output)

    def test_test1000_package_round_trip_and_resume(self):
        self.assertEqual(tuple(r4b.TEST_CHANNELS), configurations()["replace_b2long_add_r0_r1"])
        images = [Path("visible/one.png"), Path("visible/two.png")]
        with tempfile.TemporaryDirectory() as directory, patch.object(r4b, "inputs", return_value=(images, "fixed")):
            output = Path(directory)
            root = output / "candidates"
            root.mkdir()
            for channel in r4b.TEST_CHANNELS:
                candidate = root / f"{channel}.json.gz"
                save_candidates(candidate, {"one": [Box(0, (0.5, 0.5, 0.2, 0.2), 0.9)], "two": []})
                record = r4b.metadata("test", channel, images, "fixed")
                write_json(root / f"{channel}.json", {
                    **record, "candidate_sha256": digest(candidate), "status": "complete",
                })
            r4b.package_test(Path("unused"), output)
            archive = output / "results.zip"
            parsed = check_archive(archive, ["one", "two"])
            self.assertEqual(parsed["two"], [])
            self.assertEqual(len(parsed["one"]), 1)
            manifest = json.loads((output / "submission_manifest.json").read_text())
            self.assertEqual(manifest["archive_sha256"], digest(archive))
            r4b.package_test(Path("unused"), output)
            self.assertEqual(manifest["archive_sha256"], digest(archive))
            candidate.write_bytes(b"invalid")
            with self.assertRaises(ValueError):
                r4b.package_test(Path("unused"), output)


if __name__ == "__main__":
    unittest.main()
