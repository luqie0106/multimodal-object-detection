"""Fixed crop verifier. Explicit opt-in, no scheduling, no production writes."""
import argparse
from collections import defaultdict
import gzip
import importlib.util
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

from clean_inputs import (ALIGN, FLOOR, TARGET, check, clean, query, training, truth,
                          verified)

VISION = "6b82b8519e2100c24f74ab8c6c8295c0772ac5ad39eb25f1aa8e17c463a1f3fc"
WEIGHTS = "c15e1860118e6841f8f803219507dbfb630c2aa0164ab723c339b94e554bae7f"
E05 = "22e1ed8895aa9081875fd4385369caa3cf64fad89a6a3bbbd102f1f57ce728a2"


def crop_rect(p, size):
    w, h = size
    x, y, a, b = p[1:5]
    l, t = max(0, math.floor((x-.625*a)*w)), max(0, math.floor((y-.625*b)*h))
    r, d = min(w, math.ceil((x+.625*a)*w)), min(h, math.ceil((y+.625*b)*h))
    check(l < r and t < d, "empty crop")
    return l, t, r, d


def crops(root, items):
    from PIL import Image
    paths = defaultdict(list)
    for path in (root / "datasets/Train2000/visible").iterdir():
        if path.suffix.lower() in (".png", ".jpg", ".jpeg"):
            paths[path.stem].append(path)
    prev = image = None
    for stem, _, p, _ in items:
        if stem != prev:
            check(len(paths[stem]) == 1, "missing or ambiguous image")
            with Image.open(paths[stem][0]) as source:
                image = source.convert("RGB")
            prev = stem
        crop = image.crop(crop_rect(p, image.size))
        yield np.asarray(crop.resize((224, 224), Image.Resampling.BILINEAR))


def extract(root, items):
    # Same frozen trunk path and tap calculation as align_next/ir_probe.py (2c6fa2f).
    import torch
    from safetensors import safe_open
    src = root / ALIGN / "source/DEIMv2-f005f50ce565e63f6c298feccb51901a98c3d035"
    verified(src / "engine/backbone/dinov3/vision_transformer.py", VISION)
    weights = root / "weights/pretrained/deimv2/deimv2_dinov3_x_coco.safetensors"
    verified(weights, WEIGHTS)
    sys.path.insert(0, str(src / "engine/backbone"))
    from dinov3.vision_transformer import DinoVisionTransformer
    trunk = DinoVisionTransformer(name="dinov3_vits16plus")
    prefix = "backbone.dinov3."
    with safe_open(str(weights), framework="pt", device="cpu") as f:
        state = {k[len(prefix):]: f.get_tensor(k) for k in f.keys() if k.startswith(prefix)}
    trunk.load_state_dict(state, strict=True)
    trunk.eval().requires_grad_(False).cuda()
    mean = torch.tensor([.485, .456, .406], device="cuda")
    std = torch.tensor([.229, .224, .225], device="cuda")
    stream = crops(root, items)
    vectors = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for start in range(0, len(items), 8):
            batch = np.stack([next(stream) for _ in items[start:start+8]])
            x = torch.from_numpy(batch).cuda().float() / 255
            patch = trunk.patch_embed(((x - mean) / std).permute(0, 3, 1, 2).contiguous())
            b, gh, gw, _ = patch.shape
            tokens = torch.cat(((trunk.cls_token + 0 * trunk.mask_token).expand(b, -1, -1),
                                trunk.storage_tokens.expand(b, -1, -1), patch.flatten(1, 2)), dim=1)
            rope = trunk.rope_embed(H=gh, W=gw) if trunk.rope_embed is not None else None
            for block in trunk.blocks:
                tokens = block(tokens, rope)
            z = trunk.norm(tokens)[:, trunk.n_storage_tokens + 1:]
            vectors.append(z.float().mean(1).cpu().numpy())
    return np.concatenate(vectors), torch.cuda.max_memory_reserved()


def unit(x):
    x = np.asarray(x, dtype=np.float64)
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    check(np.all(np.isfinite(norm) & (norm > 0)), "invalid features")
    return x / norm


def fit(x, y):
    # Class-balanced weighted sum of squares + ||w||^2. Intercept is unpenalized.
    x, y = unit(x), np.asarray(y, dtype=float)
    check(set(y) == {-1., 1.} and len(x) == len(y), "missing polarity")
    weight = np.where(y > 0, .5 / sum(y > 0), .5 / sum(y < 0)) * len(y)
    center = np.average(x, axis=0, weights=weight)
    x = x - center
    w = np.linalg.solve((x.T * weight) @ x + np.eye(x.shape[1]), x.T @ (weight*y))
    return w, center


def penalties(models, items, features):
    x = unit(features)
    check(len(items) == len(x), "feature count")
    return np.array([np.clip((center - v) @ w, 0., 1.)
                     for (_, _, p, _), v in zip(items, x)
                     for w, center in [models[int(p[0])]]])


def placebo(items, values):
    groups = defaultdict(list)
    for j, (_, _, p, _) in enumerate(items):
        groups[int(p[0]), int(10*p[5])].append(j)
    rng = np.random.default_rng(1400)
    other = values.copy()
    for ids in groups.values():
        other[ids] = values[rng.permutation(ids)]
    return other


def adjust(base, items, values):
    check(len(items) == len(values) and np.all((values >= 0) & (values <= 1)), "penalty")
    out = {s: [list(p) for p in rows] for s, rows in base.items()}
    for (s, i, p, _), v in zip(items, values):
        check(out[s][i] == p and p[0] in TARGET and p[5] >= FLOOR, "identity mismatch")
        out[s][i][5] = float(p[5] - .5 * (p[5] - FLOOR) * v)
    # Keep input IDs and original tie order. E05 performs stable sorting.
    return out


def score_arms(root, arms):
    path = root / "e05_competition_eval.py"
    verified(path, E05)
    spec = importlib.util.spec_from_file_location("pinned_e05", path)
    e05 = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = e05
    spec.loader.exec_module(e05)

    def boxes(bank):
        return {s: [e05.Box(int(p[0]), tuple(p[1:5]), *p[5:6]) for p in rows]
                for s, rows in bank.items()}

    # H600 labels enter only here, after all arms have been frozen.
    gt = boxes(truth(root))
    scores = {k: e05.score_competition(gt, boxes(v)) for k, v in arms.items()}
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--run-approved-gpu-study", action="store_true", required=True)
    args = parser.parse_args()
    root, out = args.root.resolve(), args.output.resolve()
    check(not out.is_relative_to(root), "use a new private directory outside data root")
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    start = time.monotonic()
    base = clean(root)
    train, test = training(root, base), query(base)
    check(len(test) == 2010, "wrong H600 crop count")
    features, reserved = extract(root, train + test)
    labels = np.array([y for _, _, _, y in train])
    ids = np.array([p[0] for _, _, p, _ in train])
    models = {c: fit(features[:len(train)][ids == c], labels[ids == c]) for c in TARGET}
    np.savez(out / "heads.npz", classes=TARGET, heads=np.stack(list(models.values())))
    v = penalties(models, test, features[len(train):])
    arms = dict(base=base, crop=adjust(base, test, v),
                shuffle=adjust(base, test, placebo(test, v)))
    for key in ("crop", "shuffle"):
        with gzip.open(out / (key + ".json.gz"), "xt") as f:
            json.dump(arms[key], f, allow_nan=False)
    scores = score_arms(root, arms)
    check(abs(scores["base"]["mAP50-95"] - .604805634701648) < 1e-8, "baseline drift")
    result = dict(scores=scores, reserved_bytes=reserved, seconds=time.monotonic()-start,
                  penalized=int(np.count_nonzero(v)), train=len(train), query=len(test))
    (out / "result.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
