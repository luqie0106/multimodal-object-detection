from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from e05_competition_eval import Box, score_competition, write_json
from r3_long_eval import digest, save_candidates
from r4b_collect_candidates import metadata
from r4b_evaluate import (
    A3, BASE, FINAL_BEST, FINAL_CHANNELS, FINAL_LOW_COST, FUSION_ANCHOR, FUSION_CHANNELS, NEW, RGB5,
    bootstrap_scores, compare_soups, final_fusion_matrix, fusion_matrix, load_new, main, match_coverage, matrix,
    rank_diagnostics, run, summarize_tiles,
)


def test_registered_member_order_and_partial_matrix():
    cases = matrix(("r1_1408", "r1_tiles_2x2"))
    assert cases["baseline8"] == (BASE, None)
    names, weights = cases["a_half_r1x2"]
    by_member = dict(zip(names, weights))
    assert set(A3) == {name for name, weight in by_member.items() if weight == .5}
    assert by_member["r1_1280"] == 2
    assert cases["rgb5_r1x2"][0] == RGB5
    assert cases["r1_budget_full_and_tiles_2x2"][0] == ("r1_1408", "r1_tiles_2x2")
    assert "r1_budget_full_and_tiles_3x3" not in cases
    assert all(f"single_{name}" in matrix(NEW) for name in NEW)


def test_followup_is_cache_only_and_replays_both_controls():
    from r4a_quality_geometry import WINNER, validated_archive

    cases = fusion_matrix()
    assert list(cases)[:2] == ["baseline8", FUSION_ANCHOR]
    assert len(cases) == 9
    assert cases[FUSION_ANCHOR] == matrix(())[FUSION_ANCHOR]
    combined, weights = cases["weighted_flip_1536"]
    controlled, lower = cases["weighted_flip_1536_r1_original_x1"]
    assert combined == controlled
    assert [name for name, a, b in zip(combined, weights, lower) if a != b] == ["r1_1280"]

    box = Box(0, (.5, .5, .2, .2), .75)
    rows = {"one": [box]}
    official = score_competition(rows, validated_archive(rows))
    history = {"holdout_sha256": "fixed", "cases": {WINNER: {"competition_score": official}}, "inference": {}}
    provenance = {key: {"candidate_sha256": key, "metrics": {"gpu_inference_seconds": 10.0,
                                                           "inference_wall_seconds": 20.0}}
                  for key in FUSION_CHANNELS}
    with TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "scored").mkdir()
        source = root / "scored" / "comparison.json"
        write_json(source, {"holdout_sha256": "fixed", "candidate_provenance": provenance,
                            "cases": {FUSION_ANCHOR: {"competition_score": official}}})
        with patch("r4b_evaluate.load_history", return_value=({"one": "one.png"}, dict.fromkeys(BASE, rows), history)), \
                patch("r4b_evaluate.load_new", return_value=(dict.fromkeys(FUSION_CHANNELS, rows), provenance)), \
                patch("r4b_evaluate.read_truth_archive", return_value=(rows, {"one": (640, 360)})), \
                patch("r4b_evaluate.scene_inputs", return_value=([[0]], {"novel": {"one"}})):
            report = run(None, root, FUSION_CHANNELS, 2, fusion_followup=True)
        assert report["fusion_followup"]["source_sha256"] == digest(source)
        assert list(report["cases"]) == list(cases)
        assert report["cases"]["weighted_flip_1536"]["delta_vs_weighted_anchor_pp"]["mAP50-95"] == 0
        assert not report["raw_candidate_coverage"]


def test_final_followup_replays_recorded_controls_and_scores_only_eight_new_recipes():
    from r4a_quality_geometry import WINNER, validated_archive

    variants = final_fusion_matrix()
    assert list(variants) == ["baseline8", FUSION_ANCHOR, FINAL_BEST, FINAL_LOW_COST, *(f"F{i}" for i in range(1, 9))]
    old_recipes = set(matrix(NEW).values()) | set(fusion_matrix().values())
    assert len(set(variants.values()) - old_recipes) == 8
    best = dict(zip(*variants[FINAL_BEST]))
    low = dict(zip(*variants[FINAL_LOW_COST]))
    expected = [
        {**best, "b2long_1280": 1}, {**best, "r1_1024": 1},
        {**best, "b2long_1280": 1, "r1_1024": 1}, {**best, "r1_1280": 1},
        {**low, "b2long_1280": 1}, {**low, "r1_1280": 1},
        {**best, "r1_1280": 1, "b2long_1280": 1},
        {**best, "r1_1280": 1, "b2long_1280": 1, "r1_1024": 1},
    ]
    for i, recipe in enumerate(expected, 1):
        assert variants[f"F{i}"] == (tuple(recipe), tuple(recipe.values()))

    box = Box(0, (.5, .5, .2, .2), .75)
    rows = {"one": [box]}
    official = score_competition(rows, validated_archive(rows))
    score = {"competition_score": official}
    history = {"holdout_sha256": "fixed", "cases": {WINNER: score}, "inference": {}}
    provenance = {key: {"candidate_sha256": key, "metrics": {"gpu_inference_seconds": 1.0,
                                                           "inference_wall_seconds": 2.0}}
                  for key in FINAL_CHANNELS}
    with TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "scored").mkdir()
        (root / "scored-fusion-followup").mkdir()
        source = root / "scored" / "comparison.json"
        previous = root / "scored-fusion-followup" / "comparison.json"
        write_json(source, {"holdout_sha256": "fixed", "candidate_provenance": provenance,
                            "cases": {FUSION_ANCHOR: score}})
        write_json(previous, {"holdout_sha256": "fixed", "fusion_followup": {"source_sha256": digest(source)},
                              "cases": {FINAL_BEST: score, FINAL_LOW_COST: score}})
        with patch("r4b_evaluate.load_history", return_value=({"one": "one.png"}, dict.fromkeys(BASE, rows), history)), \
                patch("r4b_evaluate.load_new", return_value=(dict.fromkeys(FINAL_CHANNELS, rows), provenance)), \
                patch("r4b_evaluate.read_truth_archive", return_value=(rows, {"one": (640, 360)})), \
                patch("r4b_evaluate.scene_inputs", return_value=([[0]], {"novel": {"one"}})):
            report = run(None, root, FINAL_CHANNELS, 2, final_followup=True)
        assert list(report["cases"]) == list(variants)
        assert report["final_followup"]["source_sha256"] == digest(previous)
        assert report["cases"]["F8"]["delta_vs_current_best_pp"]["mAP50-95"] == 0
        assert report["cases"]["F8"]["scene_paired_bootstrap_vs_low_cost"]["mAP50-95"]["ci95_pp"] == [0, 0]
        assert "r1_1536" in report["raw_candidate_coverage"]["b2long_1280"]["reference_pool_members"]
        assert report["raw_candidate_coverage"]["r1_1536"]["coverage_and_exclusive"]["all"]["0.90"]["variant_exclusive"] == 0


def test_bootstrap_matches_official_with_repeated_same_confidence_predictions():
    target = Box(0, (.3, .3, .1, .1), .7)
    false_positive = Box(0, (.7, .7, .1, .1), .7)
    truth = {"a": [target], "b": [target]}
    predictions = {"a": [false_positive, target], "b": [target, false_positive]}
    dimensions = {"a": (1920, 1080), "b": (640, 360)}
    prepared, counts, _ = rank_diagnostics(truth, predictions, dimensions)
    repeats = [np.array([2, 1]), np.array([3, 2]), np.array([0, 2])]
    actual = bootstrap_scores(prepared, counts, repeats)
    for row, weight in zip(actual, repeats):
        stems = [stem for stem, count in zip(truth, weight) for _ in range(count)]
        official = score_competition({i: truth[stem] for i, stem in enumerate(stems)},
                                     {i: predictions[stem] for i, stem in enumerate(stems)})
        np.testing.assert_allclose(row, [official["mAP50-95"], official["AP75"], official["by_iou"]["0.90"]],
                                   atol=1e-14, rtol=0)


def test_coverage_exclusive_requires_one_to_one_matches():
    left = Box(0, (.2, .2, .1, .1))
    right = Box(0, (.8, .8, .1, .1))
    truth = {"a": [left, right, right]}
    result = match_coverage(truth, {"a": (640, 360)}, {"a": [left]}, {"a": [left, right]})
    assert result["shape/640x360"] == result["all"]
    for threshold in ("0.50", "0.75", "0.90", "0.95"):
        assert result["all"][threshold] == {
            "gt": 3, "reference": 1, "variant": 2, "reference_exclusive": 0, "variant_exclusive": 1,
        }


def test_new_candidate_reads_collection_protocol_and_checks_byte_provenance():
    channel = "r1_1408"
    image = Path("visible/example.png")
    image_hash = sha256(f"{image.as_posix()}\n".encode("utf-8")).hexdigest()
    record = metadata("holdout", channel, [image], image_hash)
    history = {
        "holdout_sha256": record["holdout_sha256"],
        "inference": {"r1_1280": {"sha256": record["checkpoint_sha256"]}},
    }
    predictions = {image.stem: [Box(0, (.5, .5, .2, .2), .6)]}
    with TemporaryDirectory() as directory:
        root = Path(directory)
        candidates = root / "candidates"
        candidates.mkdir()
        rows = candidates / f"{channel}.json.gz"
        save_candidates(rows, predictions)
        record |= {"status": "complete", "candidate_sha256": digest(rows)}
        write_json(candidates / f"{channel}.json", record)
        with patch("r4b_evaluate.validation_images", return_value=[image]):
            members, provenance = load_new(root, (channel,), {image.stem: image.name}, history)
            assert members == {channel: predictions}
            assert provenance == {channel: record}
            save_candidates(rows, {image.stem: []})
            with TestCase().assertRaisesRegex(ValueError, "Recorded candidate does not match"):
                load_new(root, (channel,), {image.stem: image.name}, history)


def test_tile_diagnostics_distinguish_original_border_and_internal_seam():
    details = {"a": {
        "original_wh": [100, 100], "tiles_xyxy": [[0, 0, 60, 100], [40, 0, 100, 100]],
        "discarded": {"seam": 3, "overlap_nms": 4},
        "source_tile_and_ltrb_edge_px": [[0, [0, 0, 6, 10]], [1, [0, 0, 0, 0]]],
    }}
    predictions = {"a": [Box(0, (.25, .5, .2, .2)), Box(0, (.75, .5, .2, .2))]}
    result = summarize_tiles(details, predictions, {"a": (100, 100)}, 1)
    assert result["all"] == result["shape/100x100"] == {
        "images": 1, "tile_passes": 2, "retained": 2, "retained_near_internal_seam": 1,
        "dropped/invalid": 0, "dropped/seam": 3, "dropped/overlap_nms": 4,
    }


def test_soup_matrix_requires_same_resolution_parents_for_the_pair_wbf():
    partial = matrix(("soup_r0_r1_1024", "soup_r0_b2long_1280", "r1_1024", "r0_1280"))
    assert partial["parents_wbf_soup_r0_r1_1024"][0] == ("r0_1024", "r1_1024")
    assert "parents_wbf_soup_r0_b2long_1280" not in partial
    assert "single_soup_r0_b2long_1280" in partial
    complete = matrix(NEW)
    assert complete["parents_wbf_soup_r0_b2long_1280"][0] == ("r0_1280", "b2long_1280")
    assert complete["parents_wbf_soup_r0_b2long_1024"][0] == ("r0_1024", "b2long_1024")
    assert complete["single_b2long_1024"][0] == ("b2long_1024",)
    assert len(complete) == 50


def test_soup_stop_requires_both_resolution_comparisons():
    recipe = "soup_r0_r1"
    cases = {}
    for side in (1024, 1280):
        key = f"{recipe}_{side}"
        cases.update({f"single_r0_{side}": {"metrics": {"mAP50-95": .45}},
                      f"single_r1_{side}": {"metrics": {"mAP50-95": .455}},
                      f"single_{key}": {"metrics": {"mAP50-95": .445}},
                      f"parents_wbf_{key}": {"metrics": {"mAP50-95": .46}},
                      f"baseline8_add_{key}": {"delta_vs_baseline_pp": {"mAP50-95": .1}}})
    combined = compare_soups(cases)[recipe]
    assert combined["status"] == "STOP"
    assert combined["resolutions"]["1024"]["baseline8_add_delta_pp"]["mAP50-95"] == .1
    cases["single_soup_r0_r1_1280"]["metrics"]["mAP50-95"] = .451
    assert compare_soups(cases)[recipe]["status"] == "EXPLORATORY"
    cases.pop("single_r1_1280")
    assert compare_soups(cases)[recipe]["status"] == "INCOMPLETE"


def test_windows_scoring_available_uses_only_completed_channels():
    with TemporaryDirectory() as directory:
        root = Path(directory)
        output = root / "score"
        cache = root / "candidates"
        cache.mkdir()
        (cache / "r1_1408.json").write_text("{}", encoding="utf-8")
        argv = ["r4b_evaluate.py", "--dataset", "datasets/Train2000", "--root", str(root), "--output", str(output),
                "--available"]
        with patch("sys.argv", argv), patch("r4b_evaluate.run", return_value={"checked": True}) as run:
            main()
            run.assert_called_once_with(None, root, ("r1_1408",), 300, Path("datasets/Train2000"),
                                        tuple(name for name in NEW if name != "r1_1408"))
        assert json.loads((output / "comparison.json").read_text()) == {"checked": True}
