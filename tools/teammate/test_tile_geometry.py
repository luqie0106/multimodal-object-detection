"""Synthetic checks for tile_geometry: python -I -m unittest test_tile_geometry (run from this directory)."""

import unittest

import tile_geometry as g


class TileGeometry(unittest.TestCase):
    def test_window_counts(self):
        self.assertEqual(len(g.windows(1920, 1080, 768, 0.2)), 6)
        self.assertEqual(len(g.windows(1920, 1080, 640, 0.2)), 8)
        self.assertEqual(g.positions(1920, 768, 0.2), [0, 614, 1152])
        self.assertEqual(g.positions(1080, 768, 0.2), [0, 312])

    def test_small_image_falls_back(self):
        self.assertEqual(g.windows(640, 360, 768, 0.2), [])

    def test_full_cover_and_overlap(self):
        for w, h in ((1920, 1080), (1000, 900)):
            wins = g.windows(w, h, 768, 0.2)
            self.assertEqual(max(x for x, _ in wins) + 768, w)
            self.assertEqual(max(y for _, y in wins) + 768, h)
            xs = sorted({x for x, _ in wins})
            self.assertTrue(all(b - a <= 768 for a, b in zip(xs, xs[1:])))  # no gaps

    def test_coordinate_roundtrip(self):
        box = (10.5, 20.25, 300.0, 400.75)
        for win in g.windows(1920, 1080, 768, 0.2):
            self.assertEqual(g.to_tile(g.to_original(box, win), win), box)
        self.assertEqual(g.to_original((1, 2, 3, 4), (614, 312)), (615, 314, 617, 316))

    def test_cross_window_dedup(self):
        # the same object seen in two overlapping windows maps to ~the same original box -> one survives (higher score)
        a = g.to_original((600, 100, 700, 200), (0, 0))
        b = g.to_original((-14, 100, 86, 200), (614, 0))
        rows = [(3, 0.6, a, 0), (3, 0.9, b, 1), (4, 0.5, a, 0), (3, 0.4, (1000, 500, 1100, 600), 2)]
        kept = g.dedup(rows)
        self.assertEqual([(r[0], r[1]) for r in kept], [(3, 0.9), (4, 0.5), (3, 0.4)])  # class-aware: label 4 kept

    def test_edge_touch_internal_vs_border(self):
        win = (614, 0)  # left side internal; top side is the original image border
        self.assertEqual(g.edge_touch((0.5, 100, 200, 300), win, 768, 1920, 1080), (True, False))
        self.assertEqual(g.edge_touch((0.5, 0.5, 200, 300), win, 768, 1920, 1080), (True, True))  # left internal + top border
        self.assertEqual(g.edge_touch((100, 100, 200, 300), win, 768, 1920, 1080), (False, False))
        last = (1152, 312)  # flush with right and bottom image borders
        self.assertEqual(g.edge_touch((100, 100, 768, 300), last, 768, 1920, 1080), (False, True))
        self.assertEqual(g.edge_touch((100, 0, 200, 300), last, 768, 1920, 1080), (True, False))  # top internal


class FallbackContract(unittest.TestCase):
    GOOD = {"status": "complete", "checkpoint_sha256": "c", "imgsz": 768, "holdout_sha256": "h", "image_list_sha256": "i", "candidate_sha256": "x"}

    def test_match_passes(self):
        g.check_fallback_contract(dict(self.GOOD), {k: v for k, v in self.GOOD.items() if k != "status"})

    def test_each_mismatch_raises(self):
        expect = {k: v for k, v in self.GOOD.items() if k != "status"}
        for k in expect:
            with self.assertRaises(ValueError):
                g.check_fallback_contract({**self.GOOD, k: "other"}, expect)
        with self.assertRaises(ValueError):
            g.check_fallback_contract({**self.GOOD, "ir_override": "zero"}, expect)

    def test_fallback_images_get_base_output_exactly(self):
        base = {"a": ["base_a"], "b": ["base_b"]}
        fused = {"a": ["fused_a"], "b": ["fused_b"]}
        out = g.merge_without_fallback(base, fused, {"b"})
        self.assertEqual(out, {"a": ["fused_a"], "b": ["base_b"]})  # fallback image b identical before/after adding the slice arm


if __name__ == "__main__":
    unittest.main()
