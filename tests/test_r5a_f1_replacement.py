import gzip
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from e05_competition_eval import Box, CLASSES, score_competition
from r4b_collect_candidates import load_cached
import r5a_f1_replacement as replacement


class F1ReplacementTests(unittest.TestCase):
    def test_frozen_slot_substitutes_only_one_of_twelve_channels(self):
        _, channels, weights, _ = replacement.frozen_state()
        box = Box(0, (0.3, 0.3, 0.2, 0.2), 0.8)
        substituted = Box(0, (0.7, 0.7, 0.1, 0.1), 0.9)
        members = {channel: {"frame": [box]} for channel in channels}
        with patch.object(replacement, "fuse", return_value=[box]) as fuse:
            replacement.fused_predictions(["frame"], channels, weights, members, {"frame": [substituted]})
        expected = [[substituted] if channel == replacement.SLOT else [box] for channel in channels]
        fuse.assert_called_once_with(expected, 0.75, weights)
        self.assertEqual(len(expected), 12)

    def test_collection_reuses_e_overlap_and_commits_both_formats(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            historical = [root / "holdout.png", root / "overlap.png"]
            scene = [root / "overlap.png", root / "e-only.png"]
            weight = root / "A0/weights/best.pt"
            weight.parent.mkdir(parents=True)
            (weight.parents[1] / "r5a_complete.json").write_text("{}")
            split = root / "split.json"
            split.write_text("{}")
            record = {
                "checkpoint": weight.as_posix(), "checkpoint_sha256": "weight", "channel": "A0",
                "modality": "rgb", "p2": False, "seed": 0, "grid": 0, "imgsz": 1024,
                "manifest_sha256": "manifest", "config_sha256": "config", "training_complete_sha256": "marker",
                "completed_epochs": 60,
            }
            calls = []

            class Model:
                task = "detect"
                names = dict(enumerate(CLASSES))
                model = SimpleNamespace(yaml={}, stride=SimpleNamespace(max=lambda: 32))
                predictor = SimpleNamespace(raw_by_image=[[]], raw_counts_by_image=[0])

                def predict(self, source, **kwargs):
                    calls.append(Path(source).stem)
                    return [SimpleNamespace(path=source, speed={"inference": 0.1})]

            box = Box(0, (0.3, 0.3, 0.2, 0.2), 0.8)
            e_root = root / "e"
            cache = root / "f1"
            with patch.multiple(replacement, SPLIT=split, E_CACHE_ROOT=e_root), \
                    patch.object(replacement, "expected_cache", return_value=record), \
                    patch.object(replacement, "evaluation_images", return_value=scene), \
                    patch.object(replacement, "raw_predictor", return_value=object()), \
                    patch.object(replacement, "read_predictions", return_value=[box]), \
                    patch.object(replacement, "reuse_candidates", side_effect=lambda path, *_: path.exists()), \
                    patch.dict(sys.modules, {"ultralytics": SimpleNamespace(YOLO=lambda _: Model())}):
                replacement.collect("A0", historical, "hash", root, cache, "0")
                self.assertEqual(calls, ["holdout", "overlap", "e-only"])
                with gzip.open(e_root / "A0.json.gz", "rt") as stream:
                    bundle = json.load(stream)
                    self.assertEqual(set(bundle["candidates"]), {"overlap", "e-only"})
                _, rows = load_cached(cache, record, load_rows=True)
                self.assertEqual(set(rows), {"holdout", "overlap"})
                calls.clear()
                replacement.collect("A0", historical, "hash", root, cache, "0")
                self.assertEqual(calls, [])
                retry_cache = root / "f1-again"
                replacement.collect("A0", historical, "hash", root, retry_cache, "0")
                self.assertEqual(calls, ["holdout"])

    def test_recall_does_not_double_count_a_duplicate(self):
        good = Box(0, (0.3, 0.3, 0.2, 0.2), 0.8)
        truth = {"a": [good]}
        for threshold in ("0.50", "0.75", "0.90"):
            self.assertEqual(replacement.recall(truth, {"a": [good, good]})[threshold]["matched"], 1)

    def test_score_replays_reference_and_keeps_overlap_as_a_separate_scope(self):
        good = Box(0, (0.3, 0.3, 0.2, 0.2), 0.8)
        truth = {"fit": [good], "clean": [good]}
        original = {"fit": [good], "clean": []}
        changed = {"fit": [good], "clean": [good]}
        recipe = {"score": {"case": "F1", "holdout_sha256": "holdout"}, "version": "frozen"}
        base = score_competition(truth, original)
        report = {"cases": {"F1": {"competition_score": base}}}
        with TemporaryDirectory() as folder:
            dataset = Path(folder)
            (dataset / "labels").mkdir()
            images = [dataset / "visible" / f"{stem}.png" for stem in truth]
            for stem in truth:
                (dataset / "labels" / f"{stem}.txt").write_text("0 0.3 0.3 0.2 0.2\n")
            with patch.object(replacement, "frozen_state", return_value=(recipe, (replacement.SLOT,), [1], report)), \
                    patch.object(replacement, "historical_inputs", return_value=({replacement.SLOT: original}, {})), \
                    patch.object(replacement, "partition", return_value={"fit": "fit", "clean": "evaluate"}), \
                    patch.object(replacement, "evaluation_images", return_value=[images[1]]), \
                    patch.object(replacement, "expected_cache", return_value={}), \
                    patch.object(replacement, "load_cached", return_value=({}, changed)):
                output = dataset / "scores"
                replacement.score(images, "holdout", dataset, ["A0"], dataset, output)
            results = json.loads((output / "comparison.json").read_text())
            self.assertEqual(results["cases"]["F1"]["scores"]["historical_600"]["competition_score"], base)
            alt = results["cases"]["F1-A0"]
            self.assertGreater(alt["delta_pp"]["F1"]["r5a_e_intersect_holdout"]["mAP50-95"], 0)
            self.assertEqual(results["r5a_e_intersect_holdout_stems"], ["clean"])


if __name__ == "__main__":
    unittest.main()
