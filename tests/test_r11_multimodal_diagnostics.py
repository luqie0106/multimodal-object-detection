import unittest

import numpy as np

import r11_multimodal_diagnostics as diagnostics


class R11DiagnosticTests(unittest.TestCase):
    def test_sample_is_fixed_and_uses_even_quantiles(self):
        names = [f"{i:04d}.jpg" for i in range(2000)]
        first = diagnostics.sample_names(names, 32, 11027)
        self.assertEqual(first, diagnostics.sample_names(names, 32, 11027))
        self.assertEqual(len(first), 32)
        self.assertEqual(len(set(first)), 32)

    def test_depth_loader_uint16_preserves_only_high_byte(self):
        source = np.array([[0, 255, 256, 257, 65535]], dtype=np.uint16)
        result, info = diagnostics.loader_depth(source)
        self.assertEqual(result.tolist(), [[0, 0, 1, 1, 255]])
        self.assertEqual(info["source_dtype"], "uint16")
        self.assertEqual(info["conversion"], "uint16 >> 8")
        self.assertEqual(info["source_unique_levels"], 5)
        self.assertEqual(info["loader_unique_levels"], 3)

    def test_uint8_depth_is_unmodified(self):
        source = np.array([[0, 17, 255]], dtype=np.uint8)
        result, info = diagnostics.loader_depth(source)
        np.testing.assert_array_equal(result, source)
        self.assertEqual(info["conversion"], "uint8 unchanged")

    def test_edge_shift_finds_small_translation(self):
        reference = np.zeros((64, 64), dtype=np.float32)
        reference[15:43, 20:25] = 255
        reference[38:43, 20:45] = 255
        moving = np.roll(reference, shift=(2, -1), axis=(0, 1))
        measured = diagnostics.bounded_edge_shift(reference, moving, radius=4)
        self.assertEqual((measured["dx"], measured["dy"]), (1, -2))
        self.assertGreaterEqual(measured["score"], measured["zero_shift_score"])

    def test_gray_conversion_accepts_single_plane(self):
        source = np.array([[0, 128, 255]], dtype=np.uint8)
        np.testing.assert_array_equal(diagnostics.grayscale(source), source.astype(np.float32))

    def test_gray_conversion_uses_bgr_order(self):
        source = np.array([[[255, 0, 0], [0, 0, 255]]], dtype=np.uint8)
        result = diagnostics.grayscale(source)
        self.assertLess(result[0, 0], result[0, 1])
        self.assertAlmostEqual(float(result[0, 0]), 29.07, delta=0.1)
        self.assertAlmostEqual(float(result[0, 1]), 76.245, delta=0.1)


if __name__ == "__main__":
    unittest.main()
