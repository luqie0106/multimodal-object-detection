"""Small synthetic R15 protocol tests; no H600 replay or installed model runtime."""

from contextlib import ExitStack
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from e05_competition_eval import Box, CLASSES, iou, score_competition
import r15_score as r15


def metrics(truth, predictions):
    value = score_competition(truth, predictions)
    return {**value, "AP50": value["mAP50"], "AP90": value["by_iou"]["0.90"],
            "AP95": value["by_iou"]["0.95"]}


def nms(rows, threshold):
    kept = []
    for category in {b.category for b in rows}:
        for box in sorted((b for b in rows if b.category == category), key=lambda b: -b.confidence):
            if not any(b.category == box.category and iou(b.xyxy, box.xyxy) > threshold for b in kept):
                kept.append(box)
    return kept


class R15ScoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.stems = [f"image{i:04d}" for i in range(600)]

    def export(self, *, training=1400, preview=False):
        folder = self.root / "export"
        folder.mkdir(exist_ok=True)
        stems = self.stems[::25] if preview else self.stems
        # Deliberately reverse export order to exercise manifest tie order.
        rows = {s: [Box(0, (.5, .5, .2, .2), .9)] for s in reversed(stems)}
        r15.save_candidates(folder / "candidates.json.gz", rows)
        report = {"training_images": training, "candidate_sha256": r15.sha(folder / "candidates.json.gz"),
                  "checkpoint_sha256": "a" * 64, "checkpoint_selection_bias": "fixed final epoch",
                  "images": len(stems), "image_stems": list(rows), "preview": preview}
        r15.write(folder / "report.json", report)
        return folder, report

    def test_exact_coverage_and_manifest_order(self):
        folder, report = self.export()
        _, bank, validation = r15.validate_candidate_dir(folder, self.stems, "rf")
        self.assertEqual(list(bank), self.stems)
        self.assertTrue(validation["fusion_eligible"])
        self.assertFalse(validation["checkpoint_hash_verified"])
        report["image_stems"][-1] = "foreign"
        r15.write(folder / "report.json", report)
        with self.assertRaisesRegex(ValueError, "coverage"):
            r15.validate_candidate_dir(folder, self.stems, "rf")

    def test_missing_extra_and_duplicate_candidate_images_rejected(self):
        path = self.root / "rows.json.gz"
        for text in ('{"a": []}', '{"a": [], "b": [], "foreign": []}', '{"a": [], "b": [], "a": []}'):
            with self.subTest(text=text):
                path.write_bytes(gzip.compress(text.encode()))
                with self.assertRaisesRegex(ValueError, "coverage|Duplicate"):
                    r15.read_candidate_rows(path, ["a", "b"])

    def test_candidate_and_available_checkpoint_hashes_verified(self):
        folder, report = self.export()
        report["candidate_sha256"] = "0" * 64
        r15.write(folder / "report.json", report)
        with self.assertRaisesRegex(ValueError, "Candidate SHA-256"):
            r15.validate_candidate_dir(folder, self.stems, "rf")
        report["candidate_sha256"] = r15.sha(folder / "candidates.json.gz")
        checkpoint = folder / "last.ckpt"
        checkpoint.write_bytes(b"synthetic checkpoint")
        report["checkpoint_path"] = "last.ckpt"
        r15.write(folder / "report.json", report)
        with self.assertRaisesRegex(ValueError, "Checkpoint SHA-256"):
            r15.validate_candidate_dir(folder, self.stems, "rf")
        report["checkpoint_sha256"] = r15.sha(checkpoint)
        r15.write(folder / "report.json", report)
        self.assertTrue(r15.validate_candidate_dir(folder, self.stems, "rf")[2]["checkpoint_hash_verified"])

    def test_raw_validation_precedes_coercion_and_filtering(self):
        path = self.root / "rows.json.gz"
        valid = [0, .5, .5, .2, .2, .9]
        invalid = [[True, *valid[1:]], [1.5, *valid[1:]], [12, *valid[1:]],
                   [0, "0.5", .5, .2, .2, .9], [0, .5, .5, .2, .2, float("nan")],
                   [0, .5, .5, float("inf"), .2, .9], [0, .5, .5, 0, .2, .9],
                   [0, .05, .5, .2, .2, .9], [0, .5, .5, .2, .2, 1.01]]
        for row in invalid:
            with self.subTest(row=row):
                path.write_bytes(gzip.compress(json.dumps({"a": [row]}).encode()))
                with self.assertRaises(ValueError):
                    r15.read_candidate_rows(path, ["a"])
        path.write_bytes(gzip.compress(json.dumps({"a": [valid] * 301}).encode()))
        with self.assertRaisesRegex(ValueError, "cap 300"):
            r15.read_candidate_rows(path, ["a"])
        path.write_bytes(gzip.compress(json.dumps({"a": [valid] * 300}).encode()))
        self.assertEqual(len(r15.read_candidate_rows(path, ["a"])["a"]), 300)

    def test_overlap_and_preview_cannot_reach_fusion(self):
        reports = [{"training_images": 2000}, {"training_images": 1400, "preview": True},
                   {"training_images": 1400, "h600_training_overlap": True}]
        for report in reports:
            with self.subTest(report=report), patch.object(r15, "runtime") as runtime:
                self.assertFalse(r15.eligibility(report)["rank_eligible"])
                with self.assertRaisesRegex(ValueError, "Health-only"):
                    list(r15.frozen_controls({}, {}, "rf", report))
                runtime.assert_not_called()
        for training in (None, 1400.0, True, 1999):
            with self.subTest(training=training), self.assertRaises(ValueError):
                r15.eligibility({"training_images": training})

    def test_preview_requires_explicit_flag_and_24_images(self):
        folder, report = self.export(preview=True)
        with self.assertRaisesRegex(ValueError, "--preview"):
            r15.validate_candidate_dir(folder, self.stems, "rf")
        _, bank, validation = r15.validate_candidate_dir(folder, self.stems, "rf", preview=True)
        self.assertEqual(list(bank), self.stems[::25])
        self.assertTrue(validation["health_only"])
        report["image_stems"].pop()
        report["images"] -= 1
        r15.write(folder / "report.json", report)
        with self.assertRaisesRegex(ValueError, "24 images"):
            r15.validate_candidate_dir(folder, self.stems, "rf", preview=True)

    def test_only_two_frozen_controls_with_exact_slot_weights(self):
        d = {"stems": ["a"], "banks": {name: {"a": [Box(i, (.5, .5, .2, .2), .8)]}
                                      for i, name in enumerate(("y", "R", "D", "F"))}}
        # 110 disjoint rows must survive NMS before WBF (no premature top100).
        candidate = {"a": [Box(5, ((i + .5) / 110, .5, .003, .01), .7) for i in range(110)]}
        original = d["banks"].copy()
        for slot, weight, replaced in (("rf", 4, "F"), ("deim", 2, "D")):
            research = SimpleNamespace(nms=nms, components=Mock(return_value=(["y", "R", "D", "F"], [3.5, 2, 2, 4])),
                                       fused=Mock(return_value={"a": []}))
            with self.subTest(slot=slot), patch.object(r15, "runtime", return_value=research), patch.object(r15, "fuse", return_value=[]) as fusion:
                controls = list(r15.frozen_controls(d, candidate, slot, {"training_images": 1400}))
                self.assertEqual([name for name, _, _ in controls], ["V09_add_candidate", "V09_replace_slot"])
                per, threshold, weights = fusion.call_args.args
                self.assertEqual(weights, [3.5, 2, 2, 4, weight])
                self.assertEqual(threshold, .75)
                self.assertEqual(len(per[-1]), 110)
                replacement, config = research.fused.call_args.args
                self.assertEqual(config, r15.V09_CONFIG)
                self.assertEqual(replacement["banks"][replaced], candidate)
                for key in set(original) - {replaced}:
                    self.assertIs(replacement["banks"][key], original[key])
                self.assertEqual(controls[0][1]["total_weight"], 11.5 + weight)
                self.assertEqual(controls[1][1]["total_weight"], 11.5)
                self.assertEqual(d["banks"], original)

    def test_preview_reads_original_24_labels_without_full_truth_assertions(self):
        labels = self.root / "labels"
        labels.mkdir()
        stems = self.stems[::25]
        for s in stems:
            # Competition GT may exceed 1; it must not be clipped to export geometry.
            (labels / f"{s}.txt").write_text("0 0.5 0.5 1.005 0.2\n")
        truth, source = r15.health_truth({"h600": {"windows_original_label_dir": str(labels)}}, stems)
        self.assertEqual(len(truth), 24)
        self.assertEqual(truth[stems[0]][0].xywh[2], 1.005)
        self.assertEqual(source["kind"], "original_labels")

    def test_health_report_never_loads_members_or_compares_to_v09(self):
        for training, preview in ((2000, False), (1400, True)):
            with self.subTest(training=training, preview=preview):
                folder, _ = self.export(training=training, preview=preview)
                selected = self.stems[::25] if preview else self.stems
                truth = {s: [] for s in selected}
                index = {"h600": {"manifest": {"path": "synthetic", "sha256": "b" * 64}}}
                index_path = self.root / "index.json"
                r15.write(index_path, index)
                research = SimpleNamespace(metrics=metrics, nms=nms, load=Mock(side_effect=AssertionError("members forbidden")))
                output = self.root / str(training)
                with ExitStack() as stack:
                    stack.enter_context(patch.object(r15, "INDEX", index_path))
                    stack.enter_context(patch.object(r15, "manifest_context", return_value=(index, self.stems)))
                    stack.enter_context(patch.object(r15, "health_truth", return_value=(truth, {"kind": "synthetic"})))
                    stack.enter_context(patch.object(r15, "runtime", return_value=research))
                    frozen = stack.enter_context(patch.object(r15, "frozen_reference", side_effect=AssertionError("V09 forbidden")))
                    controls = stack.enter_context(patch.object(r15, "frozen_controls", side_effect=AssertionError("fusion forbidden")))
                    result = r15.evaluate(folder, output, "rf", preview)
                self.assertEqual(set(result["results"]), {"candidate_raw", "candidate_nms70"})
                self.assertTrue(result["health_only"])
                self.assertFalse(result["rank_eligible"])
                self.assertIsNone(result["v09_reproduction"])
                research.load.assert_not_called()
                frozen.assert_not_called()
                controls.assert_not_called()
                for case in result["results"].values():
                    self.assertNotIn("delta_v09_pp", case)
                    self.assertEqual(case["prediction_sha256"], r15.sha(case["prediction_path"]))
                    self.assertEqual(list(r15.read(case["prediction_path"])), selected)
                    self.assertTrue(set(r15.KEYS) <= set(case["metrics"]))
                    for c in CLASSES:
                        self.assertTrue(set(r15.KEYS) <= set(case["metrics"]["per_class"][c]))
                self.assertEqual(r15.read(output / "report.json"), result)

    def test_reproduction_requires_all_five_metrics_and_prediction_parity(self):
        row = {"a": [Box(0, (.5, .5, .2, .2), .9)]}
        r15.check_reproduction(row, row, r15.V09_METRICS)
        for key in r15.KEYS:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "reproduction"):
                r15.check_reproduction(row, row, {**r15.V09_METRICS, key: r15.V09_METRICS[key] + .0001})
        with self.assertRaisesRegex(ValueError, "reproduction"):
            r15.check_reproduction(row, {"a": []}, r15.V09_METRICS)

    def test_hash_pinned_historical_geometry_preserved_but_new_exports_reject_it(self):
        path = self.root / "historical.json.gz"
        raw = {"other": [], "000105": [[0, .05, .5, .2, .2, .9]]}
        path.write_bytes(gzip.compress(json.dumps(raw).encode()))
        expected = {"000105": [Box(0, (.05, .5, .2, .2), .9)], "other": []}
        review_path = self.root / "review.json"
        r15.write(review_path, {"sources": {"B": {
            "path": str(path), "sha256": r15.sha(path), "metrics": r15.V09_METRICS,
            "config": {"yolo": 3.5, "hetero": [["rt", None, 2], ["native", .7, 2], ["rf_final", .7, 4]]}}}})
        frozen = self.root / "frozen.json"
        r15.write(frozen, {"protocol": "mmd-r14-v09-frozen-v1", "selected_candidate": "B",
                           "policy": r15.V09_POLICY, "h600_map": r15.V09_METRICS["mAP50-95"],
                           "selection_evidence": str(review_path)})
        research = SimpleNamespace(unpack=Mock(return_value=dict(reversed(list(expected.items())))))
        with patch.object(r15, "FROZEN", frozen), patch.object(r15, "V09_PREDICTION_SHA256", r15.sha(path)), \
                patch.object(r15, "runtime", return_value=research):
            saved, _ = r15.frozen_reference(list(expected))
            research.unpack.assert_called_once_with(raw)
            self.assertEqual(saved, expected)
            self.assertEqual(list(saved), list(expected))
            r15.check_reproduction(expected, saved, r15.V09_METRICS)
            with self.assertRaisesRegex(ValueError, "clipped geometry"):
                r15.read_candidate_rows(path, list(expected))
            with self.assertRaisesRegex(ValueError, "coverage"):
                r15.frozen_reference(["000105"])
            research.unpack.reset_mock()
            path.write_bytes(gzip.compress(b'{}'))
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                r15.frozen_reference(list(expected))
            research.unpack.assert_not_called()

    def test_scoring_environment_precedes_helpers_and_plain_import_preserves_gpu(self):
        # A fresh interpreter catches import-time environment and dependency leaks.
        script = '''
import builtins, os, runpy, sys
keys = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
for key in keys:
    os.environ[key] = "8"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import r15_score
assert all(os.environ[key] == "8" for key in keys)
assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
assert not any(name in sys.modules for name in ("numpy", "r14_astra_research", "postproc_eval", "r4b_collect_candidates"))
original = builtins.__import__
def checked(name, *args, **kwargs):
    if name in ("e05_competition_eval", "r14_astra_research"):
        assert all(os.environ[key] == "1" for key in keys)
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "-1"
    if name == "r14_astra_research":
        return "runtime-stub"
    return original(name, *args, **kwargs)
builtins.__import__ = checked
assert r15_score.runtime() == "runtime-stub"
for key in keys:
    os.environ[key] = "8"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
sys.argv = ["r15_score.py", "--help"]
try:
    runpy.run_path("r15_score.py", run_name="__main__")
except SystemExit as error:
    assert error.code == 0
else:
    raise AssertionError("CLI help did not exit")
'''
        result = subprocess.run([sys.executable, "-c", script], cwd=Path(r15.__file__).parent,
                                env=dict(os.environ), capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_full_report_has_exactly_five_cases_and_blocks_failed_reproduction(self):
        folder, _ = self.export()
        empty = {s: [] for s in self.stems}
        index = {"h600": {"manifest": {"path": "synthetic", "sha256": "b" * 64},
                           "truth": {"path": "synthetic-truth", "sha256": "c" * 64}}}
        index_path = self.root / "index.json"
        r15.write(index_path, index)
        d = {"stems": self.stems, "truth": empty, "sources": {"F": "synthetic"}}

        def synthetic_score(_truth, _predictions):
            return {**metrics({}, {}), **r15.V09_METRICS}

        research = SimpleNamespace(load=Mock(return_value=d), fused=Mock(return_value=empty), nms=nms,
                                   metrics=Mock(side_effect=synthetic_score))
        controls = [("V09_add_candidate", {"candidate_weight": 4}, empty),
                    ("V09_replace_slot", {"replaced_slot": "F"}, empty)]
        with ExitStack() as stack:
            stack.enter_context(patch.object(r15, "INDEX", index_path))
            stack.enter_context(patch.object(r15, "manifest_context", return_value=(index, self.stems)))
            stack.enter_context(patch.object(r15, "runtime", return_value=research))
            stack.enter_context(patch.object(r15, "frozen_reference", return_value=(empty, {})))
            control_mock = stack.enter_context(patch.object(r15, "frozen_controls", return_value=controls))
            result = r15.evaluate(folder, self.root / "scored", "rf")
            research.load.assert_called_once_with(members=True)
            research.fused.assert_called_once_with(d, r15.V09_CONFIG)
            control_mock.assert_called_once()
            self.assertEqual(set(result["results"]), {"V09", "candidate_raw", "candidate_nms70",
                                                     "V09_add_candidate", "V09_replace_slot"})
            self.assertTrue(result["v09_reproduction"]["passed"])
            for case in result["results"].values():
                self.assertEqual(case["delta_v09_pp"], dict.fromkeys(r15.KEYS, 0))
                self.assertEqual(set(case["per_class_delta_v09_pp"]), set(CLASSES))
            research.metrics.side_effect = lambda *args: {**synthetic_score(*args), "AP95": 0}
            control_mock.reset_mock()
            with self.assertRaisesRegex(ValueError, "reproduction"):
                r15.evaluate(folder, self.root / "bad-score", "rf")
            control_mock.assert_not_called()
            self.assertFalse((self.root / "bad-score").exists())

    def test_native_score_artifact_remains_separate_and_hash_checked(self):
        path = self.root / "native_score.json"
        r15.write(path, {"native_diagnostic": {"map": .1}})
        record = {"path": "native_score.json", "sha256": r15.sha(path)}
        result = r15.native_artifact(self.root, {"native_score_artifact": record})
        self.assertEqual(result["sha256"], record["sha256"])
        self.assertEqual(Path(result["path"]), path)
        with self.assertRaisesRegex(ValueError, "Native score artifact SHA-256"):
            r15.native_artifact(self.root, {"native_score_artifact": {**record, "sha256": "0" * 64}})

    def test_existing_output_fails_before_loading_inputs(self):
        with patch.object(r15, "manifest_context") as context:
            with self.assertRaises(FileExistsError):
                r15.evaluate(self.root / "missing", self.root, "rf")
            context.assert_not_called()


if __name__ == "__main__":
    unittest.main()
