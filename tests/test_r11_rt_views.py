import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import r11_rt_views as r11
from e05_competition_eval import Box, CLASSES
from r4b_collect_candidates import digest, save_candidates


class R11RTViewsTests(unittest.TestCase):
    def test_frozen_cases_hold_total_rt_weight_at_four(self):
        cases = r11.fixed_cases()
        self.assertEqual(tuple(cases), (
            "frozen_f1_rt1024_w4", "frozen_f1_rtflip_only_w4",
            "frozen_f1_rthighres_only_w4", "rt1024_2_flip1024_2",
            "rt1024_2_highres1280_2", "rt1024_flip_highres_each4_3"))
        for _, weights in cases.values():
            self.assertAlmostEqual(sum(weights), 4.0)

    def test_flip_unwarp_maps_pixel_corners_to_original(self):
        self.assertEqual(r11.unwarp_flip_xyxy(20, 4, 70, 25, 100), (30, 4, 80, 25))

    def test_original_candidate_source_is_verified_without_rewriting(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            cache, archive = root / "candidates.json.gz", root / "results.zip"
            stems = [f"image-{index}" for index in range(600)]
            save_candidates(cache, {stem: [Box(0, (.5, .5, .2, .2), .9)] for stem in stems})
            archive.write_bytes(b"frozen-original-archive")
            checked = {"checkpoint_sha256": "checkpoint"}
            image_hash = "image-list-hash"
            report = {
                "protocol": "r7-rtdetr-candidates-v1", "scope": "holdout", "preview": False,
                "images": 600, "image_stems": stems, "image_list_sha256": image_hash,
                "checkpoint_sha256": "checkpoint",
                "classes": list(CLASSES), "nms": False,
                "prediction_options": {"imgsz": 1024, "conf": .001, "max_det": 300,
                    "batch": 1, "half": False, "rect": False},
                "candidate_sha256": digest(cache), "archive_sha256": digest(archive),
            }
            (root / "report.json").write_text(json.dumps(report))
            before = (digest(cache), digest(archive))
            actual, rows = r11.original_rt(SimpleNamespace(rt_cache=root), checked, stems, image_hash)
            self.assertEqual(actual, report)
            self.assertEqual(rows["image-0"][0].confidence, .9)
            self.assertEqual((digest(cache), digest(archive)), before)


    def test_predictor_is_reset_between_flip_and_normal_views(self):
        class FakeModel:
            predictor = object()
            def predict(self, image, **kwargs):
                self.predictor = kwargs.get("predictor", "default")
                return [self.predictor]
        model = FakeModel()
        flip = type("Flip", (), {})
        self.assertIs(r11._predict_one(model, "image", {"predictor": flip}), flip)
        self.assertEqual(r11._predict_one(model, "image", {}), "default")

    def test_stop_file_is_cooperative_exit_75(self):
        with TemporaryDirectory() as directory:
            stop = Path(directory) / "STOP"
            stop.touch()
            with self.assertRaises(SystemExit) as caught:
                r11.check_stop(stop)
            self.assertEqual(caught.exception.code, 75)

    def test_score_fails_fast_when_output_already_exists(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "score.json").write_text("{}")
            with patch.object(r11, "preflight", side_effect=AssertionError("should fail before preflight")):
                with self.assertRaises(FileExistsError):
                    r11.score(SimpleNamespace(output=root))

    def test_config_source_hash_and_route_are_frozen(self):
        config, source_hash = r11.config_record()
        self.assertEqual(source_hash, sha256(r11.CONFIG.read_bytes()).hexdigest())
        self.assertEqual(config["fixed_rt_weight"], 4)
        self.assertEqual(r11.DEFAULT_RT_CACHE, r11.ROOT / "runs/val/mmd-r7-rtdetr-jobs/job-20261126-101940/candidate-export")
        self.assertEqual(config["cases"]["rt1024_flip_highres_each4_3"], {
            "original1024": 4 / 3, "flip1024": 4 / 3, "highres1280": 4 / 3})


if __name__ == "__main__":
    unittest.main()
