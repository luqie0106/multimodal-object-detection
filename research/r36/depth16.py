"""R36 reference encoder for raw 16-bit depth (numpy only, CPU). Not wired into any training code.

Contract proposed for a GPU side branch (channel order stays visible BGR/RGB, infrared, then these two depth planes):
  plane 0  z = (log(raw) - log(D_MIN)) / (log(D_MAX) - log(D_MIN)), clipped to [0, 1]; 0 where invalid
  plane 1  validity (1.0 where raw > 0, else 0.0)
Eight-bit depth sources (the 149 JPEG 360p Train2000 images) are lossy and not comparable with the 16-bit PNGs, so they are masked out
(both planes 0) instead of being shifted to look like 16-bit.
Resizing must be validity-weighted: plain bilinear/area averaging mixes holes (0) into valid pixels and fakes edges at every hole border.
"""
import numpy as np

D_MIN, D_MAX = 300.0, 20000.0
_LO, _HI = np.log(D_MIN), np.log(D_MAX)


def encode(raw, eight_bit_source=False):
    """raw: HxW uint16 (uint8 allowed only with eight_bit_source=True). Returns float32 (2, H, W)."""
    if eight_bit_source:
        return np.zeros((2,) + raw.shape, np.float32)
    if raw.dtype != np.uint16:
        raise TypeError(f'expected uint16 depth, got {raw.dtype}')
    valid = raw > 0
    z = np.clip((np.log(np.maximum(raw, 1).astype(np.float32)) - _LO) / (_HI - _LO), 0.0, 1.0)
    return np.stack([np.where(valid, z, 0.0), valid.astype(np.float32)]).astype(np.float32)


def decode(z):
    """Inverse of plane 0 for valid pixels (raw units, float)."""
    return np.exp(z * (_HI - _LO) + _LO)


def downsample(enc, k):
    """Validity-weighted k x k pooling. Returns (2, H//k, W//k): mean z over VALID pixels, and the valid fraction."""
    z, v = enc
    h, w = (z.shape[0] // k) * k, (z.shape[1] // k) * k
    zs = (z * v)[:h, :w].reshape(h // k, k, w // k, k).sum((1, 3))
    vs = v[:h, :w].reshape(h // k, k, w // k, k).sum((1, 3))
    return np.stack([np.where(vs > 0, zs / np.maximum(vs, 1e-6), 0.0), vs / (k * k)]).astype(np.float32)
