"""Synthetic contracts for the offline R11 candidate evaluator."""
import gzip
import json
from pathlib import Path
import tempfile
import unittest

from e05_competition_eval import Box, CLASSES, top_predictions
import r11_candidate_eval as r11
from r4b_collect_candidates import digest


class R11CandidateEvalTests(unittest.TestCase):
    def _cache_dir(self, stems, classes=None):
        temp = tempfile.TemporaryDirectory()
        root = Path(temp.name)
        cache = root / "candidates.json.gz"
        rows = {stem: [[0, .5, .5, .2, .2, .9]] for stem in stems}
        with gzip.open(cache, "wt", encoding="utf-8") as stream:
            json.dump(rows, stream)
        (root / "report.json").write_text(json.dumps({
            "protocol": "r11-test-candidates-v1", "scope": "holdout", "images": 600,
            "image_stems": stems, "checkpoint_sha256": "a" * 64,
            "candidate_sha256": digest(cache), "classes": list(CLASSES) if classes is None else classes,
        }))
        return temp, root

    def test_candidate_identity_requires_exact_stems_classes_and_cache_hash(self):
        stems = ["h600-a", "h600-b"]
        temp, root = self._cache_dir(stems)
        try:
            cache, report, record = r11._validate_candidate_dir(root, stems, "deim")
            self.assertTrue(cache.is_file())
            self.assertTrue(report.is_file())
            self.assertEqual(record["candidate_sha256"], digest(cache))
            with self.assertRaisesRegex(ValueError, "provenance"):
                r11._validate_candidate_dir(root, ["h600-b", "foreign-test-id"], "deim")
            record["classes"] = list(reversed(CLASSES))
            (root / "report.json").write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, "provenance"):
                r11._validate_candidate_dir(root, stems, "deim")
            record["classes"] = list(CLASSES)
            record["candidate_sha256"] = "0" * 64
            (root / "report.json").write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                r11._validate_candidate_dir(root, stems, "deim")
            record["candidate_sha256"] = digest(cache)
            record["preview"] = True
            (root / "report.json").write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, "Preview"):
                r11._validate_candidate_dir(root, stems, "deim")
            record.pop("preview")
            record["training_images"] = 2000
            (root / "report.json").write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, "1,400"):
                r11._validate_candidate_dir(root, stems, "deim")
        finally:
            temp.cleanup()

    def test_family_weight_and_top100_policy_are_fixed(self):
        stems = ["one"]
        gt = {"one": [Box(0, (.5, .5, .2, .2))]}
        channels = ["r0_1024"]
        weights = [11.0]
        common = {"one": [Box(0, (.5, .5, .2, .2), .9)]}
        # The one-member synthetic recipe carries the exact registered budget; evaluate_rows
        # checks that the replacement slot is weight one, so use a minimal F1-like 11-view map.
        channels = ["r0_1024", *[f"view{i}" for i in range(1, 12)]]
        weights = [1.0] + [1.0] * 10 + [.0]
        # Keep every registered weight positive and the YOLO budget at 11.
        weights[-1] = 0.5
        weights[-2] = 0.5
        members = {name: common for name in channels}
        candidate = {"one": [Box(0, (.5, .5, .2, .2), .99) for _ in range(105)]}
        rt = {"one": []}
        observed_weight_sums = []

        def concatenate(models, model_weights, _iou):
            self.assertEqual(len(models), len(model_weights))
            observed_weight_sums.append(sum(model_weights))
            return [box for rows in models for box in rows]

        result = r11.evaluate_rows(candidate, gt, channels, weights, members, rt,
                                   candidate_family="ir", fuse_fn=concatenate,
                                   submit_fn=top_predictions)
        self.assertEqual(len(result["predictions"]["candidate-single"]["one"]), 100)
        self.assertEqual(result["weights"]["F1_add_candidate"], 1.0)
        self.assertEqual(result["weights"]["enhanced_yolo_budget"], 11.0)
        self.assertEqual(result["weights"]["enhanced_rt_fixed"], 4.0)
        self.assertAlmostEqual(result["metrics"]["candidate-single"]["AP90"], 0.08250825082508251)
        self.assertIn(11.0, observed_weight_sums)
        self.assertIn(12.0, observed_weight_sums)
        self.assertIn(15.0, observed_weight_sums)
        self.assertEqual(result["unique_gt_hits_vs_F1+RT4"]["candidate"]["0.90"]["total"]["unique_hits"], 0)

    def test_unknown_family_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            r11.evaluate_rows({}, {}, [], [], {}, {}, candidate_family="other")

    def test_class_id_must_be_integral(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "fractional.json.gz"
            with gzip.open(path, "wt", encoding="utf-8") as stream:
                json.dump({"one": [[1.5, .5, .5, .2, .2, .9]]}, stream)
            with self.assertRaisesRegex(ValueError, "non-integer class ID"):
                r11._read_rows(path, ["one"])

    def test_prediction_coordinates_must_be_normalized(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "out_of_range.json.gz"
            with gzip.open(path, "wt", encoding="utf-8") as stream:
                json.dump({"one": [[0, 1.1, .5, .2, .2, .9]]}, stream)
            with self.assertRaisesRegex(ValueError, "Invalid candidate box"):
                r11._read_rows(path, ["one"])

    def test_unique_coverage_uses_one_to_one_matching(self):
        gt = Box(0, (.5, .5, .2, .2))
        truth = {"one": [gt, gt]}
        reference = {"one": []}
        candidate = {"one": [Box(0, (.5, .5, .2, .2), .9)]}
        hits = r11._unique_gt_hits(truth, reference, candidate)
        self.assertEqual(hits["0.75"]["total"]["unique_hits"], 1)
        self.assertEqual(hits["0.75"]["total"]["ground_truth"], 2)

    def test_existing_output_fails_before_loading_inputs(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "already-used"
            output.mkdir()
            with self.assertRaises(FileExistsError):
                r11.evaluate(Path(temp) / "missing-candidate", output,
                             dataset=Path(temp) / "missing-dataset", val_list=Path(temp) / "missing-val")


if __name__ == "__main__":
    unittest.main()
