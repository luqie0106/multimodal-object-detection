"""ECDet-X Final50 EMA Test1000 raw Top300 export (GPU, inference only, no labels).

Same arithmetic as the H600 export (research/ecdet_x/export_final_h600.py): upstream model/config built through YAMLConfig,
strict EMA load from final.pth, 1024x1024 val Resize + ImageNet Normalize from the formal config, BF16 autocast forward,
FP32 outputs into the native PostProcessor (Top300), ecdet_adapter.native_to_rows. Only the image list differs: the frozen
Test1000 identity (visible, verified file-by-file). Output rows: [class, cx, cy, w, h, confidence], original-normalized.
"""
import argparse, fcntl, gzip, hashlib, json, math, os, sys, time, traceback
from pathlib import Path

FINAL_SHA = "3359122db844dfe45df396a72304b51831f56e6c7722b888bd6e5a176f0ece4b"
CONFIG_SHA = "463f51b9594cc0219f8716073aa8e43952607d4ef0b70699556942928fd779f0"
WEIGHTS_SHA = "be9c77cd4def8aadd0cc679944ba57412f363de2d44f7c6b900289e61316314c"
LOCK = "/home/luqie/projects/mmd/runs/ops/mmd-next-stage-20261209.gpu.lock"
CLASSES = ["person", "boat", "animal", "seat", "sign", "bicycle", "car", "ball", "light", "garbage can", "uav", "tricycle"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--source-root", type=Path, required=True)
    ap.add_argument("--scripts", type=Path, required=True, help="deployed formal-scripts dir (ecdet_adapter.py)")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--test-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if sha(a.checkpoint) != FINAL_SHA or sha(a.config) != CONFIG_SHA:
        raise RuntimeError("checkpoint or config identity differs from the closed-out Final50")
    sums = dict(l.split()[::-1] for l in (a.scripts / "SHA256SUMS").read_text().splitlines() if l.strip())
    if sha(a.scripts / "ecdet_adapter.py") != sums["ecdet_adapter.py"]:
        raise RuntimeError("ecdet_adapter.py differs from the deployed SHA256SUMS")
    identity_path = a.root / "runs/data/mmd-test1000-identity/identity.json"
    identity = json.loads(identity_path.read_text())
    ids = identity["official_visible_ids"]
    if len(ids) != 1000 or len(set(ids)) != 1000:
        raise RuntimeError("Test1000 identity must list 1000 distinct visible images")
    if a.limit:
        ids = ids[:a.limit]
    from PIL import Image
    images, sizes = [], {}
    for i, name in enumerate(ids):
        rec, p = identity["files"][name], a.test_root / name
        if not p.is_file() or p.stat().st_size != rec["bytes"] or sha(p) != rec["sha256"]:
            raise RuntimeError(f"Test1000 file differs from identity: {name}")
        w, h = Image.open(p).size
        images.append(dict(id=i + 1, file_name=Path(name).name, width=w, height=h))
        sizes[i + 1] = (w, h)
    a.out.mkdir(parents=True, exist_ok=False)
    ann = a.out / "test1000_images_no_labels.json"
    ann.write_text(json.dumps(dict(images=images, annotations=[], categories=[dict(id=i, name=n) for i, n in enumerate(CLASSES)])))

    sys.path.insert(0, str(a.source_root))
    sys.path.insert(0, str(a.scripts))
    import torch
    from engine.core import YAMLConfig
    from ecdet_adapter import native_to_rows

    fd = os.open(LOCK, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise RuntimeError(f"shared GPU lock is held: {LOCK}")
    started = time.time()
    payload = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    tr = payload["ecdet_training"]
    if payload["last_epoch"] != 49 or payload["ema"]["updates"] != 35000 or tr["config_sha256"] != CONFIG_SHA \
            or tr["official_checkpoint_sha256"] != WEIGHTS_SHA:
        raise RuntimeError("final.pth is not the completed Final50 EMA")
    cfg = YAMLConfig(str(a.config), device="cuda", output_dir=str(a.out), resume=None, tuning=None)
    if cfg.yaml_cfg.get("num_classes") != 12 or cfg.yaml_cfg.get("eval_spatial_size") != [1024, 1024]:
        raise RuntimeError("config must be the fixed RGB12 1024 model")
    ds = cfg.yaml_cfg["val_dataloader"]
    ds["dataset"]["img_folder"], ds["dataset"]["ann_file"], ds["num_workers"] = str(a.test_root / "visible"), str(ann), 0
    cfg._val_dataloader = None
    loader = cfg.val_dataloader
    if len(loader.dataset) != len(ids) or loader.batch_size != 1:
        raise RuntimeError("Test1000 loader does not match the identity")
    model = cfg.model.to("cuda").eval()
    loaded = model.load_state_dict(payload["ema"]["module"], strict=True)
    if loaded.missing_keys or loaded.unexpected_keys:
        raise RuntimeError("strict EMA load failed")
    post = cfg.postprocessor
    post = post.to("cuda") if hasattr(post, "to") else post
    del payload
    values, dims, seen = {}, {}, set()
    with torch.inference_mode():
        for samples, targets in loader:
            if tuple(samples.shape) != (1, 3, 1024, 1024):
                raise RuntimeError(f"unexpected sample shape {tuple(samples.shape)}")
            iid = int(targets[0]["image_id"].item())
            if iid in seen or iid not in sizes:
                raise RuntimeError(f"unknown or duplicate image_id {iid}")
            seen.add(iid)
            w, h = sizes[iid]
            orig = targets[0]["orig_size"].tolist()  # dataset convention [w, h]
            if [float(orig[0]), float(orig[1])] != [float(w), float(h)]:
                raise RuntimeError(f"orig_size {orig} != (w,h) {(w, h)} for {iid}")
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = model(samples.to("cuda"))
            lg, bx = out["pred_logits"].float(), out["pred_boxes"].float()
            if tuple(lg.shape) != (1, 300, 12) or not (torch.isfinite(lg).all() and torch.isfinite(bx).all()):
                raise FloatingPointError(f"bad raw output for image_id={iid}")
            r = post({"pred_logits": lg, "pred_boxes": bx}, torch.tensor([[w, h]], dtype=torch.float32, device="cuda"))[0]
            stem = Path(images[iid - 1]["file_name"]).stem
            rows = native_to_rows(r, float(w), float(h))
            if not rows or len(rows) > 300 or any(not all(math.isfinite(v) for v in row) for row in rows):
                raise RuntimeError(f"invalid rows for {stem}")
            values[stem], dims[stem] = rows, [w, h]
            if len(seen) % 100 == 0:
                (a.out / "progress.json").write_text(json.dumps(dict(done=len(seen), of=len(ids), seconds=time.time() - started)))
    if seen != set(sizes) or list(values) != [Path(n).stem for n in ids] and set(values) != {Path(n).stem for n in ids}:
        raise RuntimeError("exported identities differ from Test1000 identity")
    path = a.out / "candidates.json.gz"
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump({Path(n).stem: values[Path(n).stem] for n in ids}, f, allow_nan=False)
    report = dict(split="Test1000" if not a.limit else f"Test1000-first{len(ids)}", images=len(values),
                  image_stems=[Path(n).stem for n in ids], candidate_sha256=sha(path), checkpoint_path=str(a.checkpoint),
                  checkpoint_sha256=FINAL_SHA, official_init_sha256=WEIGHTS_SHA, config_sha256=CONFIG_SHA, ema_updates=35000,
                  last_epoch=49, ema_used=True, identity_sha256=sha(identity_path), source_sha256=sha(__file__),
                  adapter_sha256=sha(a.scripts / "ecdet_adapter.py"), dimensions=dims, rows_total=sum(map(len, values.values())),
                  candidate_contract=dict(precision="BF16 autocast forward, FP32 postprocess", input_size=[1024, 1024], topk=300, nms=False,
                                          coordinates="clipped-original-normalized-cxcywh", color="RGB"),
                  row_format=["class", "cx", "cy", "w", "h", "confidence"], labels_read=False,
                  peak_cuda_allocated_mib=torch.cuda.max_memory_allocated() / 2 ** 20, seconds=time.time() - started, exit_code=0)
    (a.out / "report.json").write_text(json.dumps(report, indent=1, allow_nan=False))
    print(json.dumps(dict(images=len(values), rows=report["rows_total"], sha=report["candidate_sha256"], seconds=report["seconds"])), flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc()
        raise
