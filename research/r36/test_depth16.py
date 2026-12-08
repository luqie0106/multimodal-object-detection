"""R36 depth16 checks. Plain asserts; run as a script. Synthetic cases first, then real Train2000 depth files if a root is given."""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import depth16 as d  # noqa: E402


def synthetic():
    raw = np.full((16, 16), 8000, np.uint16)
    raw[:, :8] = 0                                    # hole on the left half
    raw[:, 8:] += np.arange(8, dtype=np.uint16) * 3   # sub-step ramp: 3 raw units per pixel, far below the 256 high-byte step
    e = d.encode(raw)
    assert e.shape == (2, 16, 16) and e.dtype == np.float32
    assert (e[:, :, :8] == 0).all() and (e[1, :, 8:] == 1).all()          # invalid -> (0,0), valid -> mask 1
    assert 0 < e[0, :, 8:].min() and e[0, :, 8:].max() < 1
    assert np.allclose(d.decode(e[0, :, 8:]), raw[:, 8:], rtol=2e-3)       # round trip
    assert (np.diff(e[0, 0, 8:]) > 0).all()                                # ramp preserved (hi8 would flatten it to one level)
    assert len(np.unique(raw[:, 8:] >> 8)) == 1
    p = d.downsample(e, 4)
    assert p.shape == (2, 4, 4)
    # block straddling the hole edge: validity-weighted mean must stay a depth value, naive area averaging would be diluted
    assert np.isclose(p[1, 0, 1], 0.0) and p[1, 0, 2] == 1.0
    mixed = d.downsample(d.encode(np.concatenate([np.zeros((4, 2), np.uint16), np.full((4, 2), 8000, np.uint16)], 1)), 4)
    naive = e[0, :4, :4].reshape(1, 4, 1, 4).mean((1, 3))
    assert np.isclose(mixed[0, 0, 0], d.encode(np.full((1, 1), 8000, np.uint16))[0, 0, 0], atol=1e-6) and np.isclose(mixed[1, 0, 0], 0.5)
    assert d.encode(np.full((3, 3), 5, np.uint8), eight_bit_source=True).sum() == 0
    try:
        d.encode(np.zeros((2, 2), np.uint8))
        raise AssertionError('uint8 must be rejected unless flagged')
    except TypeError:
        pass
    print('synthetic checks passed')


def real(root, limit):
    import cv2
    names = sorted(p.name for p in (Path(root) / 'depth').iterdir())
    seen = {'u16': 0, 'u8': 0}
    for n in names:
        im = cv2.imread(str(Path(root) / 'depth' / n), cv2.IMREAD_UNCHANGED)
        kind = 'u16' if im.dtype == np.uint16 and im.ndim == 2 else 'u8'
        if seen[kind] >= limit:
            continue
        seen[kind] += 1
        t = time.perf_counter()
        if kind == 'u16':
            e = d.encode(im)
            hi = (im >> 8)[im > 0]
            print(f'{n} {im.shape} u16 valid={e[1].mean():.3f} z[{e[0][e[1]>0].min():.3f},{e[0][e[1]>0].max():.3f}] '
                  f'levels raw={len(np.unique(im[im>0]))} hi8={len(np.unique(hi))} encode_ms={1000*(time.perf_counter()-t):.1f}')
            assert e[0][e[1] == 0].sum() == 0
        else:
            e = d.encode(im if im.ndim == 2 else im[..., 0], eight_bit_source=True)
            print(f'{n} {im.shape} dtype={im.dtype} ndim={im.ndim} masked_out sum={e.sum():.0f}')
        if all(v >= limit for v in seen.values()):
            break
    print('real checks passed', seen)


if __name__ == '__main__':
    synthetic()
    if len(sys.argv) > 1:
        real(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 3)
