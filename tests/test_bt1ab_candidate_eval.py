from types import SimpleNamespace
import unittest

import numpy as np
import torch

from bt1ab_candidate_eval import horizontal_flip_predictor, maximum_matched_count, top100_coverage
from e05_competition_eval import Box


class CandidateEvalTests(unittest.TestCase):
    def test_flip_roundtrip_restores_asymmetric_original_box(self):
        predictor = horizontal_flip_predictor()()
        predictor.model = SimpleNamespace(names={0: "person"}, pt=True, stride=32)
        predictor.imgsz = (128, 128)
        for channels in (3, 7):
            with self.subTest(channels=channels):
                image = np.zeros((64, 128, channels), dtype=np.uint8)
                image[8:32, 10:42] = np.arange(255, 255 - channels, -1, dtype=np.uint8)
                transformed = predictor.pre_transform([image])[0]
                y, x = np.where(transformed[..., 0] == 255)
                np.testing.assert_array_equal(transformed[y[0], x[0]], image[8, 10])
                pred = torch.tensor([[x.min(), y.min(), x.max() + 1, y.max() + 1, 0.9, 0]])
                network_input = torch.empty(1, channels, *transformed.shape[:2])
                result = predictor.construct_result(pred, network_input, image, "sample.png")
                torch.testing.assert_close(result.boxes.xyxy, torch.tensor([[10.0, 8.0, 42.0, 32.0]]))
                torch.testing.assert_close(result.boxes.conf, torch.tensor([0.9]))

    def test_coverage_uses_maximum_one_to_one_matches(self):
        self.assertEqual(maximum_matched_count([[0, 1], [0]]), 2)
        self.assertEqual(maximum_matched_count([[0], [0]]), 1)
        target = Box(0, (0.5, 0.5, 0.4, 0.4))
        wrong_class = Box(1, target.xywh)
        coverage = top100_coverage({"a": [target]}, {"a": [target, wrong_class]}, {"a": [wrong_class]})
        self.assertEqual(coverage["0.90"]["matched_before"], 1)
        self.assertEqual(coverage["0.90"]["matched_after"], 0)
        self.assertEqual(coverage["0.90"]["coverage_loss_percentage_points"], 100.0)


if __name__ == "__main__":
    unittest.main()
