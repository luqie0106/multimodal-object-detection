"""R23 Claude: parallel feature workers for the synthetic-transfer probe (importable top-level functions so spawn works on Windows)."""
import numpy as np
import r23_claude_probe as P

SIGN = np.array([-1, -1, 1, 1.0])
import os
LOG_B = tuple(float(x) for x in os.environ["R23_LOGB"].split(",")) if os.environ.get("R23_LOGB") else (np.log(.004), np.log(.06))
CLIP_J = .3


def _imgs(stem):
    imgs = {m: P.read_gray(stem, m) for m in P.MODS}
    return imgs, imgs["visible"].shape


def _feat(imgs, px):
    return np.concatenate([P.edge_images(imgs[m], px) for m in P.MODS], axis=2)           # (n,4,78)


def synth_stem(args):
    """GT-perturbation candidates for one Train1400 image. gt: (g,5) = cls, x1,y1,x2,y2 normalised. Frozen jitter model:
    per-box scale b ~ logUniform(.004,.06) (relative to the box dimension), per-edge offset ~ Laplace(0,b), clipped to +-.3."""
    stem, gt, seed, J = args
    if len(gt) == 0:
        return None
    imgs, (H, W) = _imgs(stem)
    rng = np.random.default_rng(seed)
    cls = np.repeat(gt[:, 0].astype(int), J)
    g_px = np.repeat(gt[:, 1:5] * np.array([W, H, W, H]), J, axis=0)
    g_px = np.clip(g_px, 0, [W, H, W, H])
    dim = np.stack([g_px[:, 2] - g_px[:, 0], g_px[:, 3] - g_px[:, 1]] * 2, 1)
    n = len(g_px)
    b = np.exp(rng.uniform(*LOG_B, size=(n, 1)))
    corr = np.clip(rng.laplace(0, b, size=(n, 4)), -CLIP_J, CLIP_J)
    px = np.clip(g_px - SIGN * corr * dim, 0, [W, H, W, H])
    wh = np.stack([px[:, 2] - px[:, 0], px[:, 3] - px[:, 1]] * 2, 1)
    ok = (wh[:, 0] >= 2) & (wh[:, 1] >= 2) & (dim[:, 0] >= 2) & (dim[:, 1] >= 2)
    px, g_px, wh, cls = px[ok], g_px[ok], wh[ok], cls[ok]
    if not len(px):
        return None
    c = np.clip(SIGN * (g_px - px) / wh, -.5, .5)
    side = np.sqrt(wh[:, 0] * wh[:, 1])
    meta = np.stack([np.log(side), np.log(wh[:, 0] / wh[:, 1]), cls], 1)
    return _feat(imgs, px).astype(np.float32), c.astype(np.float32), meta.astype(np.float32)


def real_stem(args):
    """features for given pixel boxes (V10 final boxes) of one H600 image."""
    stem, px, cls = args
    if not len(px):
        return None
    imgs, (H, W) = _imgs(stem)
    wh = np.stack([px[:, 2] - px[:, 0], px[:, 3] - px[:, 1]] * 2, 1)
    side = np.sqrt(np.maximum(wh[:, 0] * wh[:, 1], 1.0))
    meta = np.stack([np.log(side), np.log(np.maximum(wh[:, 0], 1) / np.maximum(wh[:, 1], 1)), cls], 1)
    return _feat(imgs, px).astype(np.float32), meta.astype(np.float32)
