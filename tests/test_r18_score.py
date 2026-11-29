"""Synthetic Cascade export and fixed-control regressions; no model runtime."""

from contextlib import ExitStack
import gzip
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from e05_competition_eval import Box, CLASSES, score_competition
import r18_score as r18

r15 = r18.r15


def dump_rows(path, bank):
    Path(path).write_bytes(gzip.compress(json.dumps(bank).encode(), mtime=0))


def metrics(truth, predictions):
    score = score_competition(truth, predictions)
    return {**score, "AP50": score["mAP50"], "AP90": score["by_iou"]["0.90"],
            "AP95": score["by_iou"]["0.95"]}


class R18ScoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.stems = [f"image{i:04d}" for i in range(600)]
        self.row = [0, .5, .5, .2, .2, .9]

    def export(self, count=600, **flags):
        folder = self.root / "export"
        folder.mkdir(exist_ok=True)
        selected = self.stems[:count]
        bank = {s: [self.row] for s in reversed(selected)}
        report = {"training_images": 1400, "candidate_family": "cascade", "scope": "holdout",
                  "classes": list(CLASSES), "images": count, "image_stems": list(bank),
                  "checkpoint_sha256": "a" * 64, "checkpoint_selection_bias": "fixed final epoch", **flags}
        for contract in r18.EXPORTS.values():
            path = folder / contract["file"]
            dump_rows(path, bank)
            report[contract["hash"]] = r15.sha(path)
        r15.write(folder / "report.json", report)
        return folder, report

    def test_hashes_and_manifest_order_for_all_three_exports(self):
        folder, report = self.export()
        _, banks, validation = r18.validate_candidate_dir(folder, self.stems)
        for bank in banks.values():
            self.assertEqual(list(bank), self.stems)
        self.assertTrue(validation["fusion_eligible"])
        self.assertTrue(validation["artifact_hashes_verified"])
        self.assertFalse(validation["checkpoint_hash_verified"])
        for contract in r18.EXPORTS.values():
            with self.subTest(artifact=contract["file"]):
                r15.write(folder / "report.json", {**report, contract["hash"]: "0" * 64})
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    r18.validate_candidate_dir(folder, self.stems)
        checkpoint = folder / "final.pth"
        checkpoint.write_bytes(b"synthetic checkpoint")
        report.update(checkpoint_path="final.pth", checkpoint_sha256=r15.sha(checkpoint))
        r15.write(folder / "report.json", report)
        self.assertTrue(r18.validate_candidate_dir(folder, self.stems)[2]["checkpoint_hash_verified"])
        checkpoint.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Checkpoint"):
            r18.validate_candidate_dir(folder, self.stems)

    def test_required_identity_classes_holdout_and_training_scope(self):
        folder, report = self.export()
        for changes in ({"training_images": 2000}, {"training_images": 1400.0}, {"scope": "test"},
                        {"candidate_family": "rf"}, {"classes": list(reversed(CLASSES))},
                        {"checkpoint_selection_bias": ""}, {"checkpoint_sha256": "missing"},
                        {"image_stems": [*self.stems[:-1], "Test1000"]}):
            with self.subTest(changes=changes):
                r15.write(folder / "report.json", {**report, **changes})
                with self.assertRaises(ValueError):
                    r18.validate_candidate_dir(folder, self.stems)
        for key in ("scope", "classes", "fusion_sha256", "native_sha256", "candidate_family"):
            with self.subTest(missing=key):
                r15.write(folder / "report.json", {k: v for k, v in report.items() if k != key})
                with self.assertRaisesRegex(ValueError, "required"):
                    r18.validate_candidate_dir(folder, self.stems)

    def test_row_caps_all_classes_and_original_normalized_geometry(self):
        path = self.root / "rows.json.gz"
        raw = [[c, *self.row[1:]] for c in range(12) for _ in range(1000)]
        dump_rows(path, {"a": raw})
        self.assertEqual(len(r18.read_candidate_rows(path, ["a"])["a"]), 12000)
        dump_rows(path, {"a": [*raw, self.row]})
        with self.assertRaisesRegex(ValueError, "cap 12000"):
            r18.read_candidate_rows(path, ["a"])
        dump_rows(path, {"a": [self.row] * 1001})
        with self.assertRaisesRegex(ValueError, "per-class cap 1000"):
            r18.read_candidate_rows(path, ["a"])
        for kind, cap in (("native", 100), ("fusion", 1000)):
            dump_rows(path, {"a": [self.row] * cap})
            self.assertEqual(len(r18.read_candidate_rows(path, ["a"], kind)["a"]), cap)
            dump_rows(path, {"a": [self.row] * (cap + 1)})
            with self.assertRaisesRegex(ValueError, f"cap {cap}"):
                r18.read_candidate_rows(path, ["a"], kind)
        bad = [[True, *self.row[1:]], [1.5, *self.row[1:]], [12, *self.row[1:]],
               [0, 512, 512, 20, 20, .9], [0, .05, .5, .2, .2, .9],
               [0, .5, .5, 0, .2, .9], [0, .5, .5, .2, .2, float("nan")],
               [0, .5, .5, .2, .2, 1.1], [0, .5, .5, .2, .2, .001]]
        for row in bad:
            with self.subTest(row=row):
                dump_rows(path, {"a": [row]})
                with self.assertRaises(ValueError):
                    r18.read_candidate_rows(path, ["a"])
        dump_rows(path, {"a": [[0, .5, .5, .2, .2, .05]]})
        with self.assertRaisesRegex(ValueError, "confidence"):
            r18.read_candidate_rows(path, ["a"], "native")
        for kind in r18.EXPORTS:
            dump_rows(path, {"a": [[0, .5, .5, .2, .2, r18.score_cutoff(kind)]]})
            with self.assertRaisesRegex(ValueError, "confidence"):
                r18.read_candidate_rows(path, ["a"], kind)

    def test_nms_completeness_rejects_default_fusion_cap100_and_duplicate_rows(self):
        raw = [Box(0, ((i + .5) / 130, .5, .003, .01), .9 - i * .001) for i in range(130)]
        r18.validate_postprocess(raw, raw[:100], "native", "a")
        r18.validate_postprocess(raw, raw, "fusion", "a")
        with self.assertRaisesRegex(ValueError, "incomplete.*1000"):
            r18.validate_postprocess(raw, raw[:100], "fusion", "a")
        with self.assertRaisesRegex(ValueError, "NMS .5"):
            r18.validate_postprocess([raw[0], raw[0]], [raw[0], raw[0]], "fusion", "a")
        # Same geometry with a different class is intentionally retained.
        cross_class = [raw[0], Box(1, raw[0].xywh, .8)]
        r18.validate_postprocess(cross_class, cross_class, "fusion", "a")
        r18.validate_postprocess([raw[0], Box(0, raw[0].xywh, .8)], [raw[0]], "fusion", "a")

    def test_membership_and_duplicate_or_missing_image_keys_fail_closed(self):
        folder, report = self.export(2, cpu_probe=True)
        path = folder / "fusion-candidates.json.gz"
        dump_rows(path, {s: [[1, *self.row[1:]]] for s in self.stems[:2]})
        report["fusion_sha256"] = r15.sha(path)
        r15.write(folder / "report.json", report)
        with self.assertRaisesRegex(ValueError, "absent from the raw"):
            r18.validate_candidate_dir(folder, self.stems, cpu_probe=True)
        for text in ('{"a": [], "a": []}', '{"a": []}', '{"a": [], "b": [], "test": []}'):
            path.write_bytes(gzip.compress(text.encode()))
            with self.assertRaisesRegex(ValueError, "Duplicate|coverage"):
                r18.read_candidate_rows(path, ["a", "b"])

    def test_preview_24_and_explicit_small_cpu_probe_are_health_only(self):
        folder, _ = self.export(24, preview=True)
        with self.assertRaisesRegex(ValueError, "--preview"):
            r18.validate_candidate_dir(folder, self.stems)
        self.assertTrue(r18.validate_candidate_dir(folder, self.stems, preview=True)[2]["health_only"])
        folder, report = self.export(2, cpu_probe=True)
        with self.assertRaisesRegex(ValueError, "--cpu-probe"):
            r18.validate_candidate_dir(folder, self.stems)
        validation = r18.validate_candidate_dir(folder, self.stems, cpu_probe=True)[2]
        self.assertTrue(validation["health_only"])
        self.assertFalse(validation["rank_eligible"])
        with patch.object(r15, "runtime") as runtime:
            with self.assertRaisesRegex(ValueError, "Health-only"):
                list(r18.frozen_controls({}, {}, report))
            runtime.assert_not_called()
        folder, _ = self.export(25)
        with self.assertRaisesRegex(ValueError, "1 to 24"):
            r18.validate_candidate_dir(folder, self.stems, cpu_probe=True)
        with self.assertRaisesRegex(ValueError, "24 images"):
            r18.validate_candidate_dir(folder, self.stems, preview=True)

    def test_fixed_controls_keep_cascade_above100_and_never_apply_nms70(self):
        d = {"stems": self.stems, "banks": {}}
        for category, name in enumerate(("Y", "R", "D", "F")):
            d["banks"][name] = {s: [Box(category, (.5, .5, .2, .2), .9)] for s in self.stems}
        candidate = {s: [] for s in self.stems}
        candidate[self.stems[0]] = [Box(4, ((i + .5) / 110, .5, .003, .01), .8) for i in range(110)]
        research = SimpleNamespace(components=Mock(return_value=(["Y", "R", "D", "F"], [3.5, 2, 2, 4])),
                                   nms=Mock(side_effect=lambda rows, threshold: rows))
        with patch.object(r15, "runtime", return_value=research), patch.object(r15, "fuse", return_value=[]) as fusion:
            default = list(r18.frozen_controls(d, candidate, {"training_images": 1400}))
            self.assertEqual([name for name, _, _ in default], ["V09_add_Cascade_w2", "V09_replace_D_Cascade_w2"])
            fusion.reset_mock()
            research.nms.reset_mock()
            controls = list(r18.frozen_controls(d, candidate, {"training_images": 1400}, replace_f=True))
        self.assertEqual(len(controls), 3)
        self.assertEqual([cfg["total_weight"] for _, cfg, _ in controls], [13.5, 11.5, 11.5])
        for index, slot in ((0, 4), (600, 2), (1200, 3)):
            per, threshold, weights = fusion.call_args_list[index].args
            self.assertIs(per[slot], candidate[self.stems[0]])
            self.assertEqual(len(per[slot]), 110)
            self.assertEqual(threshold, .75)
            self.assertEqual(weights, [3.5, 2, 2, 4, 2] if index == 0 else [3.5, 2, 2, 4])
        self.assertEqual(research.nms.call_count, 600)
        for stem, call in zip(self.stems, research.nms.call_args_list):
            self.assertIs(call.args[0], d["banks"]["F"][stem])
            self.assertEqual(call.args[1], .7)

    def test_coverage_is_strict_same_class_per_gt_with_unique_class_counts(self):
        # Exact IoU .75 must miss strict coverage; AP's >= matching is separate.
        whole = Box(0, (.5, .5, 1., 1.))
        boundary = Box(0, (.375, .5, .75, 1.), .9)
        boat = Box(1, (.5, .5, .5, .5))
        truth = {"a": [whole, whole, boat]}
        raw = [Box(0, whole.xywh, .01), Box(1, boat.xywh, .01)]
        banks = {"V09": {"a": [boundary]}, "old_raw_union": {"a": [Box(2, whole.xywh, .9), boat]},
                 "Cascade_raw": {"a": raw}, "Cascade_fusion_candidates": {"a": raw[:1]}}
        coverage = r18.coverage_report(truth, banks)
        self.assertEqual(coverage["banks"]["V09"]["by_iou"]["0.75"]["covered"], 0)
        self.assertEqual(coverage["banks"]["old_raw_union"]["by_iou"]["0.75"]["covered"], 1)
        self.assertEqual(coverage["banks"]["Cascade_raw"]["by_iou"]["0.95"]["covered"], 3)
        unique = coverage["uniquely_added"]["Cascade_raw"]["V09_or_old_raw_union"]["0.95"]
        self.assertEqual(unique["covered"], 2)
        self.assertEqual(unique["per_class"]["person"]["covered"], 2)
        self.assertEqual(unique["per_class"]["boat"]["covered"], 0)
        self.assertEqual(len(coverage["per_gt"]), 3)
        self.assertEqual(coverage["per_gt"][0]["max_same_class_iou"]["V09"], .75)
        self.assertIn("unequal", coverage["candidate_count_caveat"])

    def test_old_raw_union_reloads_precleanup_D_R_and_excludes_non_V09_B(self):
        d = {"stems": ["a"], "banks": {}, "sources": {}}
        for category, name in enumerate(("Y", "R", "D", "F", "B")):
            path = self.root / f"{name}.json.gz"
            dump_rows(path, {"a": [[category, *self.row[1:]]]})
            d["banks"][name] = {"a": []}
            d["sources"][name] = {"candidate": {"path": str(path), "sha256": r15.sha(path)}}
        research = SimpleNamespace(components=lambda *_: (["Y", "R", "D", "F"], [3.5, 2, 2, 4]),
                                   unpack=lambda data: {s: [Box(int(r[0]), tuple(r[1:5]), r[5]) for r in rows]
                                                        for s, rows in data.items()})
        with patch.object(r15, "runtime", return_value=research):
            bank, provenance = r18.old_raw_union(d)
        self.assertEqual([b.category for b in bank["a"]], [1, 2])
        self.assertEqual(provenance["members"], ["Y", "R", "D", "F"])

    def test_cpu_probe_writes_full_metrics_and_hashes_without_members_or_fusion(self):
        folder, _ = self.export(2, cpu_probe=True)
        truth = {s: [Box(0, (.5, .5, .2, .2))] for s in self.stems[:2]}
        index = {"h600": {"manifest": {"path": "synthetic", "sha256": "b" * 64}}}
        index_path = self.root / "index.json"
        r15.write(index_path, index)
        research = SimpleNamespace(metrics=metrics, load=Mock(side_effect=AssertionError("members forbidden")))
        with ExitStack() as stack:
            stack.enter_context(patch.object(r15, "INDEX", index_path))
            stack.enter_context(patch.object(r15, "manifest_context", return_value=(index, self.stems)))
            stack.enter_context(patch.object(r15, "health_truth", return_value=(truth, {"kind": "synthetic"})))
            stack.enter_context(patch.object(r15, "runtime", return_value=research))
            controls = stack.enter_context(patch.object(r18, "frozen_controls", side_effect=AssertionError("fusion forbidden")))
            result = r18.evaluate(folder, self.root / "score", cpu_probe=True)
        research.load.assert_not_called()
        controls.assert_not_called()
        self.assertTrue(result["health_only"])
        self.assertFalse(result["rank_eligible"])
        self.assertIsNone(result["v09_reproduction"])
        self.assertEqual(set(result["results"]), {"Cascade_native", "Cascade_raw_top100", "Cascade_fusion_top100"})
        for case in result["results"].values():
            self.assertEqual(case["prediction_sha256"], r15.sha(case["prediction_path"]))
            self.assertNotIn("delta_v09_pp", case)
            for name in CLASSES:
                self.assertTrue(set(r15.KEYS) <= set(case["metrics"]["per_class"][name]))
        self.assertEqual(r15.read(self.root / "score" / "report.json"), result)

    def test_full_score_blocks_failed_exact_v09_reproduction_before_fusion(self):
        folder, _ = self.export()
        empty = {s: [] for s in self.stems}
        d = {"stems": self.stems, "truth": empty}
        research = SimpleNamespace(metrics=metrics, load=Mock(return_value=d), fused=Mock(return_value=empty))
        with ExitStack() as stack:
            stack.enter_context(patch.object(r15, "manifest_context", return_value=({"h600": {"truth": {}}}, self.stems)))
            stack.enter_context(patch.object(r15, "runtime", return_value=research))
            stack.enter_context(patch.object(r15, "frozen_reference", return_value=(empty, {})))
            controls = stack.enter_context(patch.object(r18, "frozen_controls"))
            with self.assertRaisesRegex(ValueError, "exact prediction / five-metric reproduction"):
                r18.evaluate(folder, self.root / "rejected")
        controls.assert_not_called()
        self.assertFalse((self.root / "rejected").exists())

    def test_full_report_uses_fusion_export_and_retains_exact_baseline_gate(self):
        folder, report = self.export()
        raw_path = folder / "candidates.json.gz"
        # Low-score duplicate belongs to raw only, making wrong-bank use visible.
        dump_rows(raw_path, {s: [self.row, [*self.row[:5], .01]] for s in reversed(self.stems)})
        report["candidate_sha256"] = r15.sha(raw_path)
        r15.write(folder / "report.json", report)
        empty = {s: [] for s in self.stems}
        index = {"h600": {"manifest": {"path": "synthetic", "sha256": "b" * 64}, "truth": {}}}
        index_path = self.root / "index.json"
        r15.write(index_path, index)
        d = {"stems": self.stems, "truth": empty, "sources": {"F": "synthetic"}}
        research = SimpleNamespace(metrics=lambda *_: {**metrics({}, {}), **r15.V09_METRICS},
                                   load=Mock(return_value=d), fused=Mock(return_value=empty))
        cases = [("V09_add_Cascade_w2", {"candidate_weight": 2}, empty),
                 ("V09_replace_D_Cascade_w2", {"candidate_weight": 2}, empty)]
        with ExitStack() as stack:
            stack.enter_context(patch.object(r15, "INDEX", index_path))
            stack.enter_context(patch.object(r15, "manifest_context", return_value=(index, self.stems)))
            stack.enter_context(patch.object(r15, "runtime", return_value=research))
            stack.enter_context(patch.object(r15, "frozen_reference", return_value=(empty, {})))
            stack.enter_context(patch.object(r18, "old_raw_union", return_value=(empty, {"members": []})))
            controls = stack.enter_context(patch.object(r18, "frozen_controls", return_value=cases))
            result = r18.evaluate(folder, self.root / "full-score")
        research.fused.assert_called_once_with(d, r15.V09_CONFIG)
        self.assertEqual(len(controls.call_args.args[1][self.stems[0]]), 1)
        self.assertEqual(len(result["results"]), 6)
        self.assertTrue(result["v09_reproduction"]["prediction_box_parity"])
        self.assertEqual(set(result["coverage"]["banks"]),
                         {"V09", "old_raw_union", "Cascade_raw", "Cascade_fusion_candidates"})
        for case in result["results"].values():
            self.assertEqual(case["delta_v09_pp"], dict.fromkeys(r15.KEYS, 0))
            self.assertEqual(set(case["per_class_delta_v09_pp"]), set(CLASSES))


if __name__ == "__main__":
    unittest.main()
