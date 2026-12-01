"""CPU regression tests for the fixed R24 refinement contracts."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

import r24_data as data
import r24_model as model
import r24_refine as refine
from e05_competition_eval import Box


class DataContractTests(unittest.TestCase):
    def test_shortlist_keeps_weighted_family_winners_before_second_members(self):
        names = ["Y", "Y", "Y", "R", "R", "D", "F", "W"]
        scores = [.90, .80, .70, .85, .60, .82, .75, .70]
        members = np.asarray([[0, score, 0, source, 0, 0, 1, 1] for source, score in enumerate(scores)])

        selected = data.shortlist(members, names)

        # One strongest row per family is reserved first, then the next-best
        # member in each family; ties retain the stable source-row order.
        self.assertEqual(selected, [0, 3, 5, 6, 7, 1, 4])
        self.assertLessEqual(sum(names[int(members[i, 3])] == "Y" for i in selected), 2)
        self.assertEqual(len(selected), 7)

    def test_scene_split_never_leaks_a_scene_across_partitions(self):
        stems = [f"frame-{i}" for i in range(12)]
        scenes = {s: f"scene-{i // 3}" for i, s in enumerate(stems)}
        split = data.scene_split(stems, scenes, seed=23, fraction=.25)

        train_scenes = {scenes[s] for s in stems if split[s] == "train"}
        val_scenes = {scenes[s] for s in stems if split[s] == "val"}
        self.assertTrue(train_scenes)
        self.assertTrue(val_scenes)
        self.assertTrue(train_scenes.isdisjoint(val_scenes))
        self.assertEqual(set(split), set(stems))

    def test_synthetic_negatives_are_one_quarter_and_wrong_class_has_no_gt_match(self):
        # Twelve sparse objects yield four deterministic negative groups, with
        # enough empty image area for genuine background candidates.
        boxes = []
        for i in range(12):
            cx = .08 + (i % 4) * .27
            cy = .12 + (i // 4) * .35
            boxes.append(Box(0, (cx, cy, .035, .035), .9))
        cfg = {"synthetic_pool": 12, "jitter_scales": [.004, .02, .06, .2], "jitter_clip": .3}

        records = data.synthetic_records("train-1", "scene-1", boxes, seed=17, cfg=cfg)
        negatives = [r for r in records if not r["positive"]]
        self.assertEqual(len(negatives) / len(records), .25)
        kinds = {r["kind"] for r in negatives}
        self.assertIn("wrong_class", kinds)
        self.assertIn("background", kinds)
        for rec in records:
            self.assertFalse({"gt_id", "gt_index", "truth_id", "object_id"} & rec.keys())
            if rec["kind"] == "wrong_class":
                self.assertNotEqual(rec["category"], boxes[0].category)
                self.assertEqual(rec["quality"], [0.] * 9)
                self.assertTrue(str(rec["candidate_id"]).startswith("neg-"))
            if rec["kind"] == "background":
                self.assertTrue(all(q < .1 for q in rec["quality"]))

    def test_crop_coordinate_conversion_is_inverse(self):
        xy = np.asarray([[.12, .21, .48, .67], [.35, .31, .76, .88]], dtype=np.float64)
        extent = data.crop_extent(xy, context=1.2)
        mapped = data.to_crop(xy, extent, size=224)
        restored = data.from_crop(mapped, extent, size=224)
        np.testing.assert_allclose(restored, xy, rtol=0, atol=1e-12)

    def test_shuffle_donors_are_partition_local_and_cross_scene(self):
        rows = [
            {"stem": "a0", "scene": "A", "category": 2, "band": 0},
            {"stem": "a1", "scene": "A", "category": 2, "band": 1},
            {"stem": "b0", "scene": "B", "category": 2, "band": 0},
            {"stem": "c1", "scene": "C", "category": 2, "band": 1},
            {"stem": "d2", "scene": "D", "category": 2, "band": 2},
        ]
        donors, expanded = data.shuffle_donors(rows, seed=9)
        self.assertEqual(len(donors), len(rows))
        self.assertEqual(expanded, 1)  # d2 must expand beyond its size band.
        for i, donor in enumerate(donors):
            self.assertGreaterEqual(donor, 0)
            self.assertLess(donor, len(rows))
            self.assertNotEqual(rows[donor]["scene"], rows[i]["scene"])
            self.assertEqual(rows[donor]["category"], rows[i]["category"])
        self.assertEqual(donors, data.shuffle_donors(rows, seed=9)[0])
        with self.assertRaisesRegex(ValueError, "No cross-scene"):
            data.shuffle_donors([{"stem": "only", "scene": "A", "category": 2, "band": 0}], 1)


class ModelContractTests(unittest.TestCase):
    def test_head_shapes_cover_both_architectures_and_all_modes(self):
        batch = 2
        for mode in data.MODES:
            geo = torch.randn(batch, 9, 20)
            visual_a = torch.randn(batch, 9, 32, 7, 7)
            out_a = model.Head("A", mode)(visual_a, geo)
            self.assertEqual(tuple(out_a.shape), (batch, 9, 10), ("A", mode))

            visual_b = torch.randn(batch, 4, 32, 4, 16)
            out_b = model.Head("B", mode)(visual_b, geo)
            self.assertEqual(tuple(out_b.shape), (batch, 4), ("B", mode))

    def test_architecture_a_ties_keep_the_anchor_identity(self):
        class EqualHead(nn.Module):
            arch = "A"

            def forward(self, visual, geo):
                return torch.zeros((*geo.shape[:2], 10), dtype=geo.dtype, device=geo.device)

        options = torch.rand(3, 9, 4)
        options[..., 2:] = options[..., :2] + .1
        result, stats = model.refine(EqualHead(), torch.zeros(3, 9, 1), torch.zeros(3, 9, 20),
                                     options, torch.ones(3, 9, dtype=torch.bool), {})
        torch.testing.assert_close(result, options[:, 0])
        self.assertEqual(stats, {"identity": 3, "invalid": 0})

    def test_architecture_b_starts_at_identity_and_stays_within_bound(self):
        cfg = {"residual_bound": .1, "residual_k": .5}
        head = model.Head("B", "GI")
        self.assertTrue(torch.equal(head.net[-1].weight, torch.zeros_like(head.net[-1].weight)))
        self.assertTrue(torch.equal(head.net[-1].bias, torch.zeros_like(head.net[-1].bias)))
        anchor = torch.tensor([[.2, .3, .6, .8]])
        options = torch.cat([anchor[:, None], anchor[:, None].repeat(1, 8, 1)], dim=1)
        geo, visual = torch.zeros(1, 9, 20), torch.zeros(1, 4, 32, 4, 16)
        identity, stats = model.refine(head, visual, geo, options, torch.ones(1, 9, dtype=torch.bool), cfg)
        torch.testing.assert_close(identity, anchor)
        self.assertEqual(stats["identity"], 1)

        raw = torch.full((1, 4), 100.)
        shifted, invalid = model.corrected(anchor, raw, cfg)
        limit = .1 * .5 * torch.cat([anchor[:, 2:] - anchor[:, :2]] * 2, dim=1)
        self.assertTrue(torch.all((shifted - anchor).abs() <= limit + 1e-7))
        self.assertFalse(invalid.any())

    def test_head_gradients_are_finite_and_frozen_backbone_gets_none(self):
        cfg = {"backbone": "resnet18", "seed": 7}
        backbone = model.FrozenFeatures(cfg, test_weights=True)
        self.assertFalse(backbone.training)
        self.assertTrue(all(not p.requires_grad for p in backbone.parameters()))
        image = torch.rand(1, 3, 64, 64)
        fmap = backbone(image, "B")
        visual = torch.nn.functional.adaptive_avg_pool2d(fmap, (4, 16))[:, None].expand(-1, 4, -1, -1, -1)
        head = model.Head("B", "GI")
        value = head(visual, torch.rand(1, 9, 20)).square().mean()
        value.backward()
        self.assertTrue(all(p.grad is None for p in backbone.parameters()))
        grads = [p.grad for p in head.parameters() if p.grad is not None]
        self.assertTrue(grads)
        self.assertTrue(all(torch.isfinite(g).all() for g in grads))


class PipelineRecoveryTests(unittest.TestCase):
    @staticmethod
    def _run_fixture(root: Path):
        cfg = json.loads(Path("mmd_r24.json").read_text())
        cfg["cache_root"] = str(root / "cache")
        config_path = root / "config.json"
        config_path.write_text(json.dumps(cfg))
        output = root / "run"
        output.mkdir()
        refine.save(output / "config.json", cfg)
        (Path(cfg["cache_root"]) / "data").mkdir(parents=True)
        refine.save(Path(cfg["cache_root"]) / "data" / "manifest.json", {"schema": "fixture"})
        refine.save(output / "smoke.json", {"exit_code": 0, "arch": "A", "device": "cpu",
                                             "core_sources":{n:refine.sha(n) for n in ("r24_refine.py","r24_data.py","r24_model.py")},
                                             "config_sha256": refine.sha(output / "config.json")})
        source = root / "source-snapshot"
        source.mkdir()
        args = SimpleNamespace(command="run", output=str(output), config=str(config_path), arch="A", device="cpu",
                               allow_b=False, allow_confirm=False, a_output="unused")
        return cfg, output, source, args

    def test_failed_case_scoring_stops_before_next_model(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, output, source, args = self._run_fixture(root)
            calls = []

            def launch(_root, _source, _cfgpath, _args, stage, mode=None, **kwargs):
                calls.append((stage, mode))
                if stage == "case" and mode == "I":
                    raise RuntimeError("fixture scoring failure")

            with patch.object(refine, "validate_config"), patch.object(refine, "dependency_identity", return_value={}), \
                 patch.object(refine, "snapshot", return_value=source), patch.object(refine, "launch_stage", side_effect=launch):
                with self.assertRaisesRegex(RuntimeError, "scoring failure"):
                    refine.orchestrate(args)

            self.assertEqual([mode for stage, mode in calls if stage == "case"], ["Identity", "G", "I"])
            self.assertNotIn(("case", "GI"), calls)
            self.assertNotIn(("case", "GI-shuffle"), calls)

    def test_resume_uses_verified_train_json_without_retraining(self):
        with TemporaryDirectory() as tmp:
            case = Path(tmp) / "case"
            case.mkdir()
            weight = case / "model.pt"
            weight.write_bytes(b"fixture checkpoint")
            report = {"weight_sha256": data.sha(weight), "exit_code": 0, "history": [{"epoch": 1}]}
            data.save(case / "train.json", report)

            with patch.object(model, "Head", side_effect=AssertionError("training was rerun")), \
                 patch.object(refine, "FeatureRows", side_effect=AssertionError("training rows were loaded")):
                recovered = refine.train_case({}, "A", "GI", 23, Path("unused"), {}, case, "cpu")

            self.assertEqual(recovered, report)


if __name__ == "__main__":
    unittest.main()
