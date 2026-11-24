import gzip
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from PIL import Image

from e05_competition_eval import Box
from postproc_eval import fuse, submit
from r3_long_eval import digest
from r4a_collect_candidates import detector_record
from r4a_quality_geometry import (
    FOLD_INFERENCE_OPTIONS, FOLD_VIEWS, INITIALIZATION_SHA256, WBF_IOU,
    fit_models, make_predictions, screen, top_clusters, validate_bundle,
)
from r4a_scene_split import validate_split
from train_bt import prepare_data


def scene_fixture():
    roles = {"fit": ["f"], "select": ["s"], "quality": ["q1", "q2"], "evaluate": ["e1", "e2"]}
    train = {stem: f"C:/repo/datasets/Train2000/visible/{stem}.png" for stems in roles.values() for stem in stems}
    historical = {"h": "C:/repo/datasets/Train2000/visible/h.png"}
    return {"reviewed": True, "roles": roles, "scene_groups": {stem: stem for stem in train.keys() | historical.keys()}}, train, historical


def candidate_fixture(roles, split_hash):
    return {
        "split_sha256": split_hash,
        "inference_options": FOLD_INFERENCE_OPTIONS,
        "families": {family: {"modality": modality, "initialization_sha256": INITIALIZATION_SHA256,
                              "fit": roles["fit"][:], "select": roles["select"][:]}
                     for family, modality in (("a", "rgbdt"), ("b", "rgb"))},
        "members": [
            {"name": name, "family": family, "imgsz": size, "horizontal_flip": flip, "predictions": {
                stem: [[0, .5 if family == "a" else .46, .5, .4, .4, .9],
                       [1, .25, .25, .15, .15, .35]]
                for stem in roles["quality"] + roles["evaluate"]
            }} for name, family, size, flip in FOLD_VIEWS
        ],
    }


class R4AQualityGeometryTests(unittest.TestCase):
    def test_trace_preserves_wbf_order_and_duplicate_members(self):
        boxes = [Box(c, (x, y, .4, .4), conf) for c, x, y, conf in
                 ((0, .5, .5, .9), (0, .47, .5, .9), (1, .2, .2, .8), (2, .8, .8, .8))]
        passes = [[boxes[0], boxes[1], boxes[2]], [boxes[1], boxes[3]], []]
        picked = top_clusters(passes)
        self.assertEqual([cluster.box for cluster in picked], submit(fuse(passes, WBF_IOU), 0))
        self.assertEqual(len(picked[0].members), 3)
        self.assertEqual(top_clusters([[], [], []]), [])

    def test_split_rejects_unreviewed_and_shared_scenes(self):
        split, train, historical = scene_fixture()
        split["reviewed"] = False
        with self.assertRaisesRegex(ValueError, "human review"):
            validate_split(split, train, historical)
        split["reviewed"] = True
        validate_split(split, train, historical)
        split["scene_groups"]["e1"] = "h"
        with self.assertRaisesRegex(ValueError, "crosses roles"):
            validate_split(split, train, historical)
        split["scene_groups"]["e1"] = "q1"
        with self.assertRaisesRegex(ValueError, "crosses roles"):
            validate_split(split, train, historical)

    def test_bundle_rejects_any_fit_or_selection_on_evaluation(self):
        split, _, _ = scene_fixture()
        bundle = candidate_fixture(split["roles"], "hash")
        validate_bundle(bundle, split, "hash")
        bundle["families"]["a"]["select"] = ["e1"]
        with self.assertRaisesRegex(ValueError, "eligible fold provenance"):
            validate_bundle(bundle, split, "hash")

    def test_explicit_validation_bypasses_old_val_and_rejects_overlap(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for directory in ("visible", "labels"):
                (root / directory).mkdir()
            for stem in ("f", "s"):
                (root / "visible" / f"{stem}.png").write_bytes(b"x")
                (root / "labels" / f"{stem}.txt").write_text("0 .5 .5 .4 .4", encoding="utf-8")
            fit, select = root / "fit.txt", root / "select.txt"
            fit.write_text("C:/repo/datasets/Train2000/visible/f.png\n", encoding="utf-8")
            select.write_text("C:/repo/datasets/Train2000/visible/s.png\n", encoding="utf-8")
            run = root / "run"
            run.mkdir()
            prepare_data(run, root, root / "absent-historical-split", "rgb", train_list=fit, val_list=select)
            self.assertEqual((run / "data" / "val.txt").read_text(), f"{root.as_posix()}/visible/s.png\n")
            with self.assertRaisesRegex(ValueError, "image-disjoint"):
                prepare_data(run, root, root / "absent-historical-split", "rgb", train_list=fit, val_list=fit)

    def test_collector_checks_completed_detector_against_used_manifests(self):
        split, train, _ = scene_fixture()
        with TemporaryDirectory() as folder:
            run = Path(folder)
            (run / "data").mkdir()
            (run / "data" / "train.txt").write_text(train["f"], encoding="utf-8")
            (run / "data" / "val.txt").write_text(train["s"], encoding="utf-8")
            (run / "weights").mkdir()
            (run / "weights" / "best.pt").write_bytes(b"fixture")
            (run / "provenance.json").write_text(json.dumps({"weights_sha256": INITIALIZATION_SHA256,
                "arguments": {"val_list": "select.txt", "modality": "rgb", "epochs": "2",
                              "full": "False", "resume": "False"}}), encoding="utf-8")
            (run / "results.csv").write_text("epoch\n1\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "incomplete"):
                detector_record(run, "rgb", split["roles"])
            (run / "results.csv").write_text("epoch\n1\n2\n", encoding="utf-8")
            self.assertEqual(detector_record(run, "rgb", split["roles"])["select"], ["s"])
            (run / "data" / "val.txt").write_text(train["e1"], encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "different select"):
                detector_record(run, "rgb", split["roles"])

    def test_score_and_coordinate_changes_are_orthogonal(self):
        true_box = Box(0, (.5, .5, .4, .4), .9)
        near_box = Box(0, (.46, .5, .4, .4), .9)
        clusters = {"q1": top_clusters([[true_box], [near_box]]), "q2": top_clusters([[true_box], [near_box]])}
        families = ["a", "b"]
        rank, geometry, _ = fit_models(clusters, {"q1": [true_box], "q2": [true_box]},
                                       {"q1": "s1", "q2": "s2"}, families)
        result = make_predictions(clusters, families, rank, geometry)
        a, b, c = (result[name]["q1"][0] for name in "ABC")
        self.assertEqual((a.category, a.xywh), (b.category, b.xywh))
        self.assertEqual((a.category, a.confidence), (c.category, c.confidence))
        self.assertNotEqual(a.confidence, b.confidence)
        self.assertNotEqual(a.xywh, c.xywh)

    def test_screen_runs_a_b_c_and_pairs_scenes(self):
        split, train, historical = scene_fixture()
        roles = split["roles"]
        with TemporaryDirectory() as folder:
            root = Path(folder)
            split_path, candidates, archive = root / "split.json", root / "candidates.json.gz", root / "train.zip"
            split_path.write_text(json.dumps(split), encoding="utf-8")
            with gzip.open(candidates, "wt", encoding="utf-8") as stream:
                json.dump(candidate_fixture(roles, digest(split_path)), stream)
            pixel = BytesIO()
            Image.new("RGB", (20, 20)).save(pixel, format="PNG")
            with ZipFile(archive, "w") as z:
                for stem in roles["quality"] + roles["evaluate"]:
                    z.writestr(f"visible/{stem}.png", pixel.getvalue())
                    z.writestr(f"labels/{stem}.txt", "0 .5 .5 .4 .4\n")
            with patch("r4a_scene_split.official_lists", return_value=(train, historical)):
                result = screen(archive, split_path, candidates, 4)
        self.assertEqual(set(result["cases"]), {"A", "B", "C"})
        self.assertEqual(result["cases"]["A"]["coverage"], result["cases"]["B"]["coverage"])
        self.assertEqual(result["fit_examples"], {"centroids": 4, "alternatives": 4})
        self.assertEqual(result["paired_scene_bootstrap"]["groups"], 2)
        self.assertEqual(result["paired_scene_bootstrap"]["repeats"], 4)
        self.assertEqual(result["cases"]["A"]["metrics"], result["cases"]["B"]["metrics"])
        self.assertGreater(result["cases"]["C"]["metrics"]["AP95"], result["cases"]["A"]["metrics"]["AP95"])


if __name__ == "__main__":
    unittest.main()
