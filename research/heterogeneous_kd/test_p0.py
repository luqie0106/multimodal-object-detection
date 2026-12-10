import importlib
import json
import os
from pathlib import Path
import tempfile
import unittest

from e05_competition_eval import Box, score_competition
from research.heterogeneous_kd import post_export, train


def load_fixed_pool_without_environment_side_effect():
    keys = ("CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS")
    old = {key: os.environ.get(key) for key in keys}
    module = importlib.import_module("research.heterogeneous_kd.fixed_pool")
    for key, value in old.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value
    return module


class HeterogeneousKDP0Tests(unittest.TestCase):
    def test_paired_identity_excludes_kd_receipts_and_deployment_paths(self):
        ordinary = {"code_checkout": "/ordinary/deploy", "source_commit": "abc",
                    "sources": {"staged/engine/deim/deim_criterion.py": "same"},
                    "cache_manifests": {}}
        kd = {"code_checkout": "/kd/deploy", "source_commit": "abc",
              "sources": {"staged/engine/deim/deim_criterion.py": "same"},
              "cache_manifests": {"C4": {"sha256": "teacher-only"}}}
        self.assertEqual(train.paired_source_identity(ordinary), train.paired_source_identity(kd))
        base = {"seed": 7, "coverage_receipt_sha256": None, "cache_joint_identity": None}
        kd_identity = {"seed": 7, "coverage_receipt_sha256": "coverage-only", "cache_joint_identity": "cache-only"}
        self.assertEqual(train.paired_control_identity(base, ordinary),
                         train.paired_control_identity(kd_identity, kd))
        changed = {**kd, "sources": {"staged/engine/deim/deim_criterion.py": "different"}}
        self.assertNotEqual(train.paired_source_identity(ordinary), train.paired_source_identity(changed))

    def test_fixed_pool_writer_and_reader_share_the_named_results_contract(self):
        fixed_pool = load_fixed_pool_without_environment_side_effect()
        names = fixed_pool.POOL_NAMES
        results = {name: {"status": "complete", "exit_code": 0, "full_pool_evaluation": True}
                   for name in names}
        receipt = fixed_pool.complete_receipt(candidate_sha="candidate", source_sha="source",
                    pool_runner_sha="runner", old_manifest_sha="manifest", heads=[], results=results, scope="H600")
        self.assertEqual(receipt["status"], "passed")
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "ordinary"
            export = run / "h600-export-score" / "real"
            export.mkdir(parents=True)
            candidate_path = export / "candidates.json.gz"
            candidate_path.write_bytes(b"candidate bytes")
            candidate_sha = train.sha(candidate_path)
            score_path = run / "h600-export-score" / "score.json"
            score_path.write_text(json.dumps({"status": "scored", "images": 600, "split": "H600",
                                             "candidate_sha256": candidate_sha,
                                             "checkpoint_sha256": "final-ema"}), encoding="utf-8")
            complete_path = run / "complete.json"
            control_identity = {"seed": 7}
            complete_path.write_text(json.dumps({"status": "complete", "arm": "rgb", "mode": "train",
                "epochs": 3, "global_update": 2100, "full_h600_export_and_score": True,
                "final_ema_sha256": "final-ema", "control_identity": control_identity,
                "h600_score_sha256": train.sha(score_path)}), encoding="utf-8")
            receipt["candidate_sha256"] = candidate_sha
            pool_path = Path(tmp) / "pool.json"
            pool_path.write_text(json.dumps(receipt), encoding="utf-8")
            binding = train.verify_ordinary_control(run, pool_path, control_identity)
            self.assertEqual(binding["candidate_sha256"], candidate_sha)
            receipt["candidate_sha256"] = "wrong-candidate"
            pool_path.write_text(json.dumps(receipt), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "pool receipt candidate"):
                train.verify_ordinary_control(run, pool_path, control_identity)

    def test_frozen_h600_adapter_controls_accept_100_of_101_and_reject_negatives(self):
        self.assertTrue(post_export.score_adapter_controls()["passed"])
        raw_good = {"positive": [[0, .5, .5, .2, .2, .9]]}
        raw_wrong_xy = {"positive": [[0, .1, .1, .2, .2, .9]]}
        raw_wrong_class = {"positive": [[1, .5, .5, .2, .2, .9]]}
        truth = {"positive": [Box(0, (.5, .5, .2, .2))]}
        for raw, expected in ((raw_good, 100 / 101), (raw_wrong_xy, 0.0), (raw_wrong_class, 0.0)):
            prediction = post_export.adapt_candidates_for_competition(raw, ["positive"])
            actual = score_competition(truth, prediction)["per_class"]["person"]["AP50"]
            self.assertEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()
