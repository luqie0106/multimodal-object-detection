"""Synthetic boundary checks only. Run with python smoke.py."""
import numpy as np
from mechanisms import corner_targets, corner_proposals, depth_pairs, background_swap


def smoke():
    heat, reg, mask = corner_targets([[0, 0, 32, 16], [1, 1, 13, 11]], 32, 16)
    assert heat[0, 0, 0] == 1 and not mask[0, 0, 0] and mask[1, 3, 7]
    np.testing.assert_allclose(reg[1, 3, 7], [1, 1, np.log(5), np.log(3)])
    tl = [[10, 5, 32, 25, .9], [0, 0, 2, 2, .5]]
    br = [[50, 45, 30, 25, .7], [80, 90, 72, 82, .99]]
    d, p, used = corner_proposals(tl, br, 100, 90)
    assert used.tolist() == [True, False]
    assert d[0].tolist() == [10, 5, 54, 45] and p[0].tolist() == [10, 5, 50, 45]
    assert np.array_equal(corner_proposals(tl, [], 100, 90)[1], d)
    assert corner_proposals([], br, 100, 90)[1].shape == (0, 4)

    a = np.arange(1, 33, dtype=np.uint16) * 100
    z = np.tile(np.repeat(np.r_[a, a[::-1]], 5), (320, 1))
    i, j, real, shift = depth_pairs(z)
    assert len(i) > 0 and (real == -shift).all()
    assert np.all(i // 32 == j // 32)
    assert np.array_equal(real, depth_pairs(z[:, ::-1], flip=True)[2])
    assert not len(depth_pairs(np.zeros_like(z))[0])

    rgb = np.zeros((2, 1024, 1024, 3), np.uint8)
    rgb[1] = 120
    rgb += (np.arange(1024, dtype=np.uint16) // 128).astype(np.uint8)[None, None, :, None]
    boxes = [[[127, 128, 300, 320]], [[1010, 1010, 1024, 1024]]]
    x, n = background_swap(rgb, boxes, 46, True)
    y, k = background_swap(rgb, boxes, 46, False)
    assert n == k == 16 and np.any(x != y)
    assert np.array_equal(x != rgb, y != rgb)
    for out in (x, y):
        assert np.array_equal(out[:, 112:336, 111:316], rgb[:, 112:336, 111:316])
        assert np.array_equal(out[:, 994:, 994:], rgb[:, 994:, 994:])
        assert np.array_equal(np.bincount(out.ravel()), np.bincount(rgb.ravel()))
    print("PASS synthetic corner pairing, depth signs and protected background swaps")


if __name__ == "__main__":
    smoke()
