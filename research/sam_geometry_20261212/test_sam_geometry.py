"""CPU checks of the SAM-G1 boundaries that a wrong convention would silently break.

Run without pytest:  python -B research/sam_geometry_20261212/test_sam_geometry.py
The SAM2 integration test needs the official sam2 package (random weights, no
checkpoint); it is skipped when sam2 or torch is not importable.
"""
import copy
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from e05_competition_eval import Box, iou  # noqa: E402


def test_protocol_matches_repository_receipts():
    p = C.load_protocol()
    fusion = json.loads((C.REPO / "docs/evidence/ecdet_fusion_20261210/results.json").read_text())
    closeout = json.loads((C.REPO / "docs/evidence/ecdet_closeout_20261210/receipt.json").read_text())["score"]
    for name, job in (("P2E2", "V38-dual22-control-ECDet2"), ("P13E2", "V38-dual44-control-ECDet2")):
        assert p["sources"][name]["sha256"] == fusion[job]["prediction_sha256"]
        assert p["sources"][name]["recorded_map50_95"] == fusion[job]["metrics"]["mAP50-95"]
        assert fusion[job]["job"]["family"] == [["ECDet", 2.0]] and fusion[job]["job"]["version"] == "V38"
    assert p["sources"]["ECDet"]["sha256"] == closeout["nms_sha256"]
    assert p["sources"]["ECDet"]["recorded_map50_95"] == closeout["primary_metrics_nms70_top100"]["mAP50-95"]


def test_coordinates_round_trip_and_iou_invariance():
    for size in ((1920, 1080), (640, 360)):
        W, H = size
        boxes = [Box(3, (0.5, 0.25, 0.1, 0.2), 0.7), Box(0, (0.05, 0.9, 0.1, 0.2), 0.1)]
        px = C.to_pixel(boxes, size)
        assert np.allclose(px[0], [0.45 * W, 0.15 * H, 0.55 * W, 0.35 * H])
        back = [C.to_box(px[i], size, b) for i, b in enumerate(boxes)]
        assert all(b.category == o.category and b.confidence == o.confidence for b, o in zip(back, boxes))
        assert np.allclose([b.xywh for b in back], [o.xywh for o in boxes], atol=1e-15)
        # Normalized IoU used by the scorer equals pixel IoU.
        a, b = Box(1, (0.4, 0.4, 0.2, 0.1)), Box(1, (0.42, 0.41, 0.2, 0.12))
        pa, pb = C.to_pixel([a], size), C.to_pixel([b], size)
        assert abs(iou(a.xyxy, b.xyxy) - C.iou_pairs(pa, pb)[0]) < 1e-12
        # SAM2 box prompt: right/bottom edges become the last pixel index in the 1024 frame.
        p = C.sam_prompt(np.array([[10.0, 20.0, 110.0, 220.0]]), size)
        s = 1024 / np.array([W, H, W, H])
        assert np.allclose(p[0] * s, [10 * s[0], 20 * s[1], 110 * s[2] - 1, 220 * s[3] - 1])


def test_mask_stats_uses_continuous_edges():
    import torch
    from extract import mask_stats
    H, W = 40, 64
    logits = torch.full((4, H, W), -5.0)
    logits[0, 10:20, 30:50] = 5.0                     # rows 10..19, cols 30..49
    logits[2, 0:H, 0:W] = 5.0                         # whole image
    logits[3, 5:9, 5:9] = 0.5                         # positive but below the stability offset
    logits[3, 5:7, 5:7] = 5.0
    low = torch.full((4, 256, 256), -5.0)
    low[0, 10:20, 10:20] = 5.0
    low[0, 100:110, 100:110] = 5.0                    # second component
    low[2] = 5.0
    low[3, 5:9, 5:9] = 5.0
    boxes = torch.tensor([[30.0, 10.0, 40.0, 20.0], [0, 0, 10, 10], [0, 0, W, H], [0, 0, W, H]], dtype=torch.float64)
    st = mask_stats(logits, low, boxes, 1.0, np.ones((3, 3), int))
    assert st["sam"][0].tolist() == [30, 10, 50, 20] and st["area"][0] == 200
    assert st["inside"][0] == 100                     # pixel centres 30.5..39.5 inside [30, 40]
    assert np.isnan(st["sam"][1]).all() and st["area"][1] == 0
    assert st["sam"][2].tolist() == [0, 0, W, H]
    assert st["ncomp"][0] == 2 and abs(st["largest"][0] - 0.5) < 1e-6
    assert st["stability"][0] == 1.0 and abs(st["stability"][3] - 4 / 16) < 1e-6


def test_strategies_keep_identity_class_score_and_order():
    size = (100, 100)
    rows = [Box(1, (0.5, 0.5, 0.4, 0.4), 0.9), Box(2, (0.2, 0.2, 0.2, 0.2), 0.5), Box(4, (0.8, 0.8, 0.2, 0.2), 0.1)]
    d = C.to_pixel(rows, size)
    sam = d + np.array([[2.0, -2.0, 1.0, 10.0], [0, 0, 0, 0], [np.nan] * 4])
    ev = {"sam": sam, "area": np.array([10, 10, 0])}
    s1, f1, _ = C.apply(rows, ev, size, "S1", None)
    assert f1.tolist() == [True, False, False] and s1[1] is rows[1] and s1[2] is rows[2]
    assert np.allclose(C.to_pixel(s1[:1], size), sam[:1])
    s2, f2, move = C.apply(rows, ev, size, "S2", {"step": 0.5, "max_move_fraction": 0.1})
    # Extent 40 px: moves of 2, 2, 1 px pass the 4 px gate; the 10 px bottom move is rejected.
    assert np.allclose(move[0], [1.0, -1.0, 0.5, 0.0]) and f2.tolist() == [True, False, False]
    assert [b.category for b in s2] == [1, 2, 4] and [b.confidence for b in s2] == [0.9, 0.5, 0.1]


def test_official_sam2_prompt_path_with_random_weights():
    try:
        import torch
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
    except ImportError:
        print("skip: sam2/torch not importable")
        return
    from extract import extract_image
    torch.manual_seed(0)
    predictor = SAM2ImagePredictor(build_sam2("configs/sam2.1/sam2.1_hiera_t.yaml", None, device="cpu"))
    size = (640, 360)
    image = (np.random.default_rng(0).random((360, 640, 3)) * 255).astype(np.uint8)
    a = np.array([[10.0, 20.0, 200.0, 300.0], [300.5, 40.25, 420.0, 100.0]])
    prompts = {"X": a, "Y": np.vstack([a[1:], [[0.0, 0.0, 640.0, 360.0]]])}
    fields, timing = extract_image(predictor, image, prompts, size, chunk=2, offset=1.0, structure=np.ones((3, 3), int))
    assert timing["prompts"] == 3 and predictor._orig_hw == [(360, 640)]
    for name, d in prompts.items():
        f = fields[name]
        assert np.array_equal(f["prompt"], d) and len(f["area"]) == len(d)
        ok = f["area"] > 0
        assert np.isnan(f["sam"][~ok]).all() and np.isfinite(f["sam"][ok]).all()
        assert (f["sam"][ok][:, [0, 1]] >= 0).all() and (f["sam"][ok][:, 2] <= 640).all() and (f["sam"][ok][:, 3] <= 360).all()
    assert all(np.array_equal(fields["X"][k][1], fields["Y"][k][0], equal_nan=True) for k in fields["X"])
    # The official prompt transform maps our prompt linearly into the 1024 x 1024 frame.
    _, _, _, box = predictor._prep_prompts(None, None, C.sam_prompt(a, size), None, True)
    expected = C.sam_prompt(a, size) * (1024 / np.array([640, 360, 640, 360]))
    assert np.allclose(box.reshape(-1, 4).numpy(), expected, atol=1e-4)


def synthetic(n_img=10, informative=True, seed=0):
    """Small H600-like case: GT, noisy detector boxes, and SAM boxes that are GT or random."""
    rng = np.random.default_rng(seed)
    stems = [f"im{i:02d}" for i in range(n_img)]
    dims = {s: (640, 360) if i % 5 == 0 else (1920, 1080) for i, s in enumerate(stems)}
    scene = {s: f"sc{i // 2}" for i, s in enumerate(stems)}
    fold = {s: i % 5 for i, s in enumerate(stems)}
    truth, rows, evid = {}, {}, {}
    for s in stems:
        W, H = dims[s]
        gt, cand, sam = [], [], []
        for k in range(6):
            w, h = rng.uniform(30, 200), rng.uniform(30, 200)
            x, y = rng.uniform(0, W - w), rng.uniform(0, H - h)
            g = np.array([x, y, x + w, y + h])
            gt.append(C.to_box(g, (W, H), Box(k % 3, (0, 0, 1, 1), 1.0)))
            d = g + rng.normal(0, 0.04, 4) * np.array([w, h, w, h])
            cand.append(C.to_box(d, (W, H), Box(k % 3, (0, 0, 1, 1), float(rng.uniform(0.05, 1)))))
            sam.append(g if informative else d + rng.normal(0, 0.04, 4) * np.array([w, h, w, h]))
        truth[s], rows[s] = gt, cand
        d = C.to_pixel(cand, (W, H))
        sam = np.clip(np.array(sam), 0, [W, H, W, H])
        n = len(cand)
        evid[s] = {"prompt": d, "sam": sam, "area": np.full(n, 100), "inside": np.full(n, 90),
                   "iou_pred": rng.uniform(0.5, 1, n).astype(np.float32), "stability": np.ones(n, np.float32),
                   "ncomp": np.ones(n, np.int16), "largest": np.ones(n, np.float32)}
    return stems, truth, dims, scene, fold, rows, evid


def small_protocol():
    p = copy.deepcopy(C.load_protocol())
    p["bootstrap"]["draws"] = 40
    return p


def test_probe_s2_paired_coverage():
    from diagnose import build, derive, probe_s2_coverage
    p, size = small_protocol(), (128, 128)
    gt = [Box(c, (50 / 128, 50 / 128, 100 / 128, 100 / 128)) for c in range(5)]
    rows = [C.to_box([0, 0, w, w], size, b) for w, b in zip((94, 96, 96, 94), gt)]
    # New missed by both whole boxes; lost; empty mask; new also found by S1; last GT has no row.
    ev = {key: np.ones(4) for key in C.FIELDS}
    ev.update(prompt=C.to_pixel(rows, size), area=np.array([7000, 88**2, 0, 10000]),
              sam=np.array([[0, 0, 100, 70], [0, 0, 88, 88], [np.nan] * 4, [0, 0, 100, 100]]))
    T, A = build(["x"], {"x": gt}, {"x": size}, {}, {"x": 0}, {"x": rows}, {"x": ev},
                 p["analysis"], s2_params=p["strategies"]["S2"])
    derive(T, A, p["analysis"])
    assert np.isclose(C.iou_pairs(T["s2"], T["g"])[0], 0.9118)  # 97 x 94
    assert probe_s2_coverage(T, p["analysis"]["gate_threshold"]) == {
        "iou_threshold": 0.9, "gt": 5, "new": 2, "lost": 1, "net": 1, "new_missed_by_box_oracle": 1}


def test_diagnosis_separates_information_from_order_statistics():
    from diagnose import decide, diagnose
    p = small_protocol()
    for informative in (True, False):
        stems, truth, dims, scene, fold, rows, evid = synthetic(informative=informative)
        sources = {"P2E2": rows}
        report = diagnose(stems, truth, dims, scene, fold, sources, {s: {"P2E2": evid[s]} for s in stems}, p)
        gm = report["P2E2"]["gate_metrics"]
        acc, gain = gm["direction_accuracy"]["point"], gm["oracle_gain_over_control_pp"]["point"]
        gate = decide("probe", p, report["P2E2"], gm)
        assert gate["engineering_ok"]
        if informative:   # SAM == GT: every move is toward GT and beats equally sized random moves.
            oracle = report["P2E2"]["oracle_ap"]["oracle_box"]   # 12-class mean: AP is equal at every IoU
            assert acc == 1.0 and gain > 0 and oracle["AP95"] == oracle["AP50"] > report["P2E2"]["oracle_ap"]["S0"]["AP95"]
            assert gate["passed"]
        else:             # SAM is noise: no directional information beyond chance.
            assert 0.35 < acc < 0.65


def test_strategy_evaluation_and_bootstrap_kernel_agree():
    import r38_r39_evaluate as E
    from evaluate import decide, evaluate
    p = small_protocol()
    stems, truth, dims, scene, fold, rows, evid = synthetic(informative=True)
    sources = {name: rows for name in ("ECDet", "P2E2", "P13E2")}
    base = E.metrics(truth, rows)["mAP50-95"]
    for name in sources:
        p["sources"][name]["recorded_map50_95"] = base
    ev = {s: {name: evid[s] for name in sources} for s in stems}
    report, predictions = evaluate(stems, truth, dims, scene, fold, sources, ev, p)
    s1 = report["P2E2"]["arms"]["S1"]
    assert s1["metrics"]["AP95"] == s1["metrics"]["AP50"] and s1["paired"]["mAP50-95"]["delta_pp"] > 0
    assert report["P2E2"]["arms"]["S2"]["paired"]["mAP50-95"]["delta_pp"] > 0
    assert decide(report, p)["decision"] == "report-to-owner"
    assert [b.confidence for b in predictions["P2E2"]["S1"][stems[0]]] == [b.confidence for b in rows[stems[0]]]


def synthetic_root(tmp, torch, build_sam2):
    """600-image H600-shaped root (manifest, truth, dims, folds, three sources, images) and a tiny checkpoint."""
    import gzip
    import r38_r39_evaluate as E
    from PIL import Image, ImageDraw
    rng = np.random.default_rng(1)
    stems = [f"s{i:03d}" for i in range(600)]
    big = set(stems[:40])                                   # 40 images at 1080p in 4 scenes, the rest 360p
    dims = {s: (1920, 1080) if s in big else (640, 360) for s in stems}
    scene = {s: (f"b{i // 10}" if s in big else f"n{i // 8}") for i, s in enumerate(stems)}
    counts = np.full(600, 6)
    counts[:428] += 1                                       # 4028 GT, as the frozen reader requires
    vis = tmp / "datasets/Train2000/visible"
    vis.mkdir(parents=True)
    truth, sources, lines = {}, {n: {} for n in C.SOURCES}, []
    for s, n in zip(stems, counts):
        W, H = dims[s]
        ext = ".png" if s in big else ".jpg"
        image = Image.new("RGB", (W, H), (90, 90, 90))
        draw = ImageDraw.Draw(image)
        gt, cand = [], []
        for k in range(n):
            w, h = rng.uniform(0.05, 0.3) * W, rng.uniform(0.05, 0.3) * H
            x, y = rng.uniform(0, W - w), rng.uniform(0, H - h)
            draw.rectangle([x, y, x + w, y + h], fill=tuple(int(v) for v in rng.integers(0, 255, 3)))
            b = C.to_box(np.array([x, y, x + w, y + h]), (W, H), Box(k % 12, (0, 0, 1, 1), 1.0))
            gt.append([b.category, *b.xywh, 1.0])
            jitter = np.array([x, y, x + w, y + h]) + rng.normal(0, 3, 4)
            c = C.to_box(jitter, (W, H), Box(k % 12, (0, 0, 1, 1), float(rng.uniform(0.01, 1))))
            cand.append([c.category, *c.xywh, c.confidence])
        image.save(vis / f"{s}{ext}")
        lines.append(f"C:/Users/96451/projects/mmd/datasets/Train2000/visible/{s}{ext}")
        truth[s] = gt
        sources["ECDet"][s] = cand
        sources["P2E2"][s] = cand[:4] + [[r[0], r[1], r[2], r[3] * 0.9, r[4], r[5]] for r in cand[4:]]
        sources["P13E2"][s] = cand[:3]
    (tmp / ".e02-split").mkdir()
    (tmp / ".e02-split/multimodal_val_30.txt").write_text("\n".join(lines) + "\n")
    (tmp / "runs/val").mkdir(parents=True)
    (tmp / "runs/val/truth.json.gz").write_bytes(gzip.compress(json.dumps({"truth": truth}).encode()))
    (tmp / "runs/val/dimensions.json").write_text(json.dumps({s: list(v) for s, v in dims.items()}))
    folds = [[{"stem": s, "scene": scene[s]} for s in stems[f::5]] for f in range(5)]
    (tmp / "split.json").write_text(json.dumps({"folds": folds}))
    spec = {k: {"path": p, "sha256": C.sha(tmp / p)} for k, p in (
        ("manifest", ".e02-split/multimodal_val_30.txt"), ("truth", "runs/val/truth.json.gz"),
        ("dimensions", "runs/val/dimensions.json"), ("folds", "split.json"))}
    spec["truth"]["selector"] = "truth"
    (tmp / "spec.json").write_text(json.dumps(spec))
    protocol = copy.deepcopy(C.load_protocol())
    protocol["spec"] = "spec.json"
    protocol["model"]["config"] = "configs/sam2.1/sam2.1_hiera_t.yaml"
    gt_boxes = E.unpack(truth)
    for name, rows in sources.items():
        path = tmp / (f"{name}.json" if name == "ECDet" else f"{name}.json.gz")
        raw = json.dumps({"images": {}, "rows": rows} if name == "ECDet" else rows).encode()
        path.write_bytes(raw if name == "ECDet" else gzip.compress(raw))
        protocol["sources"][name].update(path=path.name, sha256=C.sha(path),
                                         recorded_map50_95=E.metrics(gt_boxes, E.unpack(rows))["mAP50-95"])
    (tmp / "protocol.json").write_text(json.dumps(protocol))
    ckpt = tmp / "tiny.pt"
    torch.manual_seed(0)
    torch.save({"model": build_sam2("configs/sam2.1/sam2.1_hiera_t.yaml", None, device="cpu").state_dict()}, ckpt)
    return ckpt, {s: scene[s] for s in stems}


def test_cli_chain_on_synthetic_h600():
    """Real entrypoints end to end on CPU (about 10-15 min). Enable with SAM_G1_E2E=1."""
    import os
    import tempfile
    if os.environ.get("SAM_G1_E2E") != "1":
        print("skip: set SAM_G1_E2E=1 for the CLI chain")
        return
    import torch
    from sam2.build_sam import build_sam2
    import diagnose
    import evaluate
    import extract
    with tempfile.TemporaryDirectory() as name:
        tmp = Path(name)
        ckpt, _ = synthetic_root(tmp, torch, build_sam2)
        real = C.PROTOCOL
        C.PROTOCOL = tmp / "protocol.json"
        try:
            ev = tmp / "runs/research/sam/evidence"
            common = ["--root", str(tmp), "--out", str(ev), "--checkpoint", str(ckpt), "--device", "cpu"]
            sys.argv = ["extract.py", *common, "--stage", "probe"]
            extract.main()
            probe = json.loads((ev / "stage-probe.json").read_text())
            assert probe["images"] == 16 and probe["new"] == 16 and probe["exit_code"] == 0
            sys.argv = ["diagnose.py", "--root", str(tmp), "--evidence", str(ev), "--stage", "probe"]
            diagnose.main()
            dp = json.loads((ev.parent / "diagnosis-probe.json").read_text())
            assert dp["gate"]["stage"] == "probe" and set(dp["sources"]) == set(C.SOURCES)
            assert "s2_vs_s0_coverage" in dp["sources"]["P2E2"]
            sys.argv = ["extract.py", *common, "--stage", "full"]
            extract.main()
            full = json.loads((ev / "stage-full.json").read_text())
            assert full["images"] == 600 and full["reused"] == 16 and full["new"] == 584
            sys.argv = ["diagnose.py", "--root", str(tmp), "--evidence", str(ev), "--stage", "full"]
            diagnose.main()
            gate = json.loads((ev.parent / "diagnosis-full.json").read_text())["gate"]
            assert gate["stage"] == "B"
            if not gate["passed"]:          # random weights: the stop rule must block stages C/D
                sys.argv = ["evaluate.py", "--root", str(tmp), "--evidence", str(ev)]
                try:
                    evaluate.main()
                    raise AssertionError("stage C/D ran although stage B failed")
                except SystemExit as stop:
                    assert "Stage B did not pass" in str(stop)
            forced = tmp / "forced-gate.json"           # exercise C/D wiring regardless of the random model
            forced.write_text(json.dumps({"gate": {"stage": "B", "passed": True}}))
            sys.argv = ["evaluate.py", "--root", str(tmp), "--evidence", str(ev), "--diagnosis", str(forced)]
            evaluate.main()
            rep = json.loads((ev.parent / "strategies/report.json").read_text())
            assert rep["exit_code"] == 0 and rep["verdict"]["decision"] in ("close", "report-to-owner")
            assert len(rep["predictions"]) == 6 and all(Path(v["path"]).exists() for v in rep["predictions"].values())
        finally:
            C.PROTOCOL = real


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok", t.__name__, flush=True)
    print(f"{len(tests)} tests passed")
