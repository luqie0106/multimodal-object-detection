import unittest

import numpy as np
import torch

from bt1a_modality_ablation import VARIANTS, MaskedPredictor


class ModalityAblationTests(unittest.TestCase):
    def test_only_selected_input_channels_are_zeroed(self):
        image = np.broadcast_to(np.arange(10, 80, 10, dtype=np.uint8), (64, 96, 7)).copy()
        cases = {
            "full": [10, 20, 30, 40, 50, 60, 70],
            "zero_ir": [10, 20, 30, 0, 0, 0, 70],
            "zero_depth": [10, 20, 30, 40, 50, 60, 0],
            "zero_ir_depth": [10, 20, 30, 0, 0, 0, 0],
        }
        for name, values in cases.items():
            with self.subTest(variant=name):
                predictor = MaskedPredictor(zero_channels=VARIANTS[name])
                predictor.model = type("Backend", (), {"ch": 7, "fp16": False, "pt": True, "stride": 32})()
                predictor.device = torch.device("cpu")
                predictor.imgsz = (128, 128)
                tensor = predictor.preprocess([image])
                torch.testing.assert_close(tensor[0, :, 48, 64], torch.tensor(values) / 255)
                padding = [114 if i not in VARIANTS[name] else 0 for i in range(7)]
                torch.testing.assert_close(tensor[0, :, 0, 0], torch.tensor(padding) / 255)
                np.testing.assert_array_equal(image[0, 0], [10, 20, 30, 40, 50, 60, 70])


if __name__ == "__main__":
    unittest.main()
