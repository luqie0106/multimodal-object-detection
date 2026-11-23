import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from bt1ab_candidate_eval import FOUR, MEMBERS
from bt1_nms_probe import evaluate_fusion, main
from e05_competition_eval import Box


class NmsProbeTests(unittest.TestCase):
    def test_cli_uses_the_verified_four_reference(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            model = root / "model.pt"
            model.touch()
            (root / "labels").mkdir()
            (root / "labels/img.txt").write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf-8")
            manifest = root / "val.txt"
            manifest.write_text("datasets/Train2000/visible/img.png\n", encoding="utf-8")
            reference = root / "reference.json"
            reference.write_text(json.dumps({
                "holdout_sha256": sha256(manifest.read_bytes()).hexdigest(),
                "experiment": dict.fromkeys(("mAP50-95", "AP50", "AP75", "AP90", "AP95"), 0.0),
            }), encoding="utf-8")
            output = root / "out"
            args = [
                "bt1_nms_probe.py", "--model", str(model), "--val-list", str(manifest), "--dataset", str(root),
                "--reference", str(reference), "--output", str(output), "--device", "cpu",
            ]
            one_image = {"img": [Box(0, (0.5, 0.5, 0.4, 0.4), 0.9)]}
            candidates = dict.fromkeys(("pre_nms", "nms_0.70", "nms_0.80"), one_image)
            with patch.object(sys, "argv", args), patch("e05_competition_eval.HOLDOUT_SIZE", 1), patch(
                "bt1_nms_probe.collect_candidates", return_value=candidates,
            ):
                main()
            score = json.loads((output / "comparison.json").read_text(encoding="utf-8"))
            delta = score["stages"]["nms_0.70"]["delta_vs_verified_four_percentage_points"]["mAP50-95"]
            self.assertGreater(delta, 0.0)
            self.assertEqual(score["inference_options"]["max_det"], 1000)

    def test_fusion_replay_replaces_only_b1024_without_inference(self):
        holdout_hash = "holdout"
        stem = "image"
        row = [0, 0.5, 0.5, 0.4, 0.4, 0.9]
        cache = {
            "holdout_sha256": holdout_hash,
            "members": {name: {"predictions": {stem: [row]}} for name in MEMBERS},
        }
        candidates = {stage: {stem: [Box(0, tuple(row[1:5]), row[5])]} for stage in ("nms_0.70", "nms_0.80")}
        truth = {stem: [Box(0, tuple(row[1:5]))]}
        with TemporaryDirectory(prefix="nms-fusion-test-") as temp:
            root = Path(temp)
            cache_path, output = root / "cache.json.gz", root / "out"
            output.mkdir()
            with gzip.open(cache_path, "wt", encoding="utf-8") as stream:
                json.dump(cache, stream)
            results = evaluate_fusion(candidates, cache_path, holdout_hash, truth, output, None)
            self.assertEqual(set(results), {"nms_0.70", "nms_0.80"})
            self.assertEqual(results["nms_0.70"]["members"], FOUR)
            self.assertEqual(results["nms_0.80"]["metrics"], results["nms_0.70"]["metrics"])
            self.assertEqual(len(list(output.glob("fusion_*.zip"))), 2)


if __name__ == "__main__":
    unittest.main()
