"""Single frozen P13-swap3 + restricted SAM S2 at 33%; offline, no labels."""
import json
import os
import sys
import time
from pathlib import Path
from zipfile import ZipFile

root = Path.cwd()
stage = Path(__file__).resolve().parent
out = stage.parent
g1 = root / "runs/research/sam-geometry-20261212/src/research/sam_geometry_20261212"
replay_dir = root / "runs/research/sam-geometry-20261212/strength-47bb080/research/sam_geometry_20261212"
sys.path[:0] = [str(g1), str(replay_dir), str(root)]
import numpy as np
import torch
from PIL import Image
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
import common as C
from extract import extract_image, gpu_guard, sam2_commit
from production_strength import interpolate
from r32_production import text
from r32_cross_package import results_audit
from make_results_zip import write_archive

start = time.monotonic()
plan_path = stage / "frozen.json"
plan = json.loads(plan_path.read_text())
assert plan["strength_percent"] == 33
parent = root / plan["parent"]
weights = root / plan["weights"]
id_file = root / "runs/data/mmd-test1000-identity/identity.json"
identity = json.loads(id_file.read_text())
bank_file = parent / "fused_predictions.json.gz"
base_zip = parent / "results.zip"
for p, key in [(weights, "weights_sha"), (C.PROTOCOL, "g1_protocol_sha"),
               (base_zip, "base_zip_sha"), (bank_file, "base_predictions_sha"), (id_file, "identity_sha")]:
    assert C.sha(p) == plan[key], (p, key)
import r15_score as P
import r38_r39_evaluate as E
rows = E.unpack(P.read(bank_file))
ids = {Path(n).stem: n for n in identity["official_visible_ids"]}
assert len(ids) == len(rows) == 1000 and set(ids) == set(rows)
with ZipFile(base_zip) as z:
    assert set(z.namelist()) == {s + ".txt" for s in rows}
    assert all(z.read(s + ".txt") == text(r) for s,r in rows.items())
protocol = C.load_protocol()
ext = protocol["extraction"]
assert sam2_commit() == protocol["model"]["commit"]
lock = gpu_guard(ext["gpu_lock"], ext["min_free_gib"])
torch.cuda.reset_peak_memory_stats()
model = build_sam2(protocol["model"]["config"], str(weights), device="cuda")
predictor = SAM2ImagePredictor(model)
structure = np.ones((3,3), int) if ext["component_connectivity"] == 8 else None
refined, edited, prompts, empty = {}, 0, 0, 0
for i, (stem, boxes) in enumerate(rows.items(), 1):
    name = ids[stem]
    file = root / "datasets/Test1000" / name
    ref = identity["files"][name]
    assert file.stat().st_size == ref["bytes"] and C.sha(file) == ref["sha256"]
    with Image.open(file) as im:
        size = im.size
        image = np.array(im.convert("RGB"))
    if boxes:
        evidence, t = extract_image(predictor, image, {"base": C.to_pixel(boxes, size)}, size,
                                    ext["chunk"], ext["stability_offset"], structure)
        ev = evidence["base"]
        prompts += int(t["prompts"])
        empty += int((ev["area"] == 0).sum())
        new = interpolate(boxes, ev, size, protocol["strategies"]["S2"], plan["strength_percent"])
    else:
        new = boxes
    assert len(new) == len(boxes)
    assert all(a.category == b.category and a.confidence == b.confidence for a,b in zip(boxes,new))
    edited += sum(a.xywh != b.xywh for a,b in zip(boxes,new))
    refined[stem] = new
    if i % 50 == 0:
        print(i, "/", len(rows), round(time.monotonic()-start,1), flush=True)

delivery = out / "delivery"
delivery.mkdir(exist_ok=False)
path = delivery / "results.zip"
write_archive(refined, path)
audit = results_audit(path, list(rows))
with ZipFile(base_zip) as b, ZipFile(path) as z:
    assert z.testzip() is None
    for s in rows:
        name = s + ".txt"
        old_lines = [r.split() for r in b.read(name).splitlines()]
        new_lines = [r.split() for r in z.read(name).splitlines()]
        assert len(new_lines) == len(old_lines)
        assert [(r[0],r[5]) for r in old_lines] == [(r[0],r[5]) for r in new_lines]
report = {"plan_sha256": C.sha(plan_path), "source_sha256": C.sha(__file__), "base_predictions_sha256": C.sha(bank_file),
          "base_zip_sha256": C.sha(base_zip), "g1_protocol_sha256": C.sha(C.PROTOCOL), "weight_sha256": C.sha(weights),
          "identity_sha256":C.sha(id_file), "g1_extractor_sha256":C.sha(g1/"extract.py"), "g1_common_sha256":C.sha(g1/"common.py"),
          "interpolation_sha256":C.sha(replay_dir/"production_strength.py"), "sam2_commit":sam2_commit(),
          "strength_percent":33, "coordinate_changes_unrounded":edited,"unique_prompts":prompts,"empty_masks":empty,
          "audit":audit, "gpu_peak_allocated_mib":torch.cuda.max_memory_allocated()/2**20,
          "gpu_peak_reserved_mib":torch.cuda.max_memory_reserved()/2**20, "wall_seconds":time.monotonic()-start,
          "rows_class_confidence_order_unchanged":True, "labels_read":False,"submitted":False,"exit_code":0,
          "results_sha256": C.sha(path)}
C.write_json(delivery / "manifest.json", report)
print(json.dumps(report), flush=True)
