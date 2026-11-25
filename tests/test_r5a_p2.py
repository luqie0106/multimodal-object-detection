import unittest

try:
    import torch
except ImportError:
    torch = None

from r5a_p2 import transfer_state, transfer_yolo11_p2


@unittest.skipIf(torch is None, "torch is not installed")
class P2TransferTests(unittest.TestCase):
    def test_detect_branches_map_by_stride_and_new_p2_is_the_only_uninitialized_branch(self):
        source = {
            "model.10.weight": torch.ones(2),
            "model.23.cv2.0.0.weight": torch.ones(3),
            "model.23.cv2.1.0.weight": torch.ones(4),
            "model.23.cv3.0.2.weight": torch.ones(80, 3),
            "model.23.cv3.1.2.weight": torch.ones(80, 4),
        }
        target = {
            "model.10.weight": torch.zeros(2),
            "model.25.cv1.weight": torch.zeros(5),
            "model.26.cv2.0.0.weight": torch.zeros(6),
            "model.26.cv2.1.0.weight": torch.zeros(3),
            "model.26.cv2.2.0.weight": torch.zeros(4),
            "model.26.cv3.0.2.weight": torch.zeros(12, 6),
            "model.26.cv3.1.2.weight": torch.zeros(12, 3),
            "model.26.cv3.2.2.weight": torch.zeros(12, 4),
        }
        copied, summary = transfer_state(source, target)
        self.assertTrue(torch.equal(copied["model.26.cv2.1.0.weight"], source["model.23.cv2.0.0.weight"]))
        self.assertTrue(torch.equal(copied["model.26.cv2.2.0.weight"], source["model.23.cv2.1.0.weight"]))
        self.assertNotIn("model.26.cv3.1.2.weight", copied)
        self.assertEqual(summary["new_p2_tensors"], 1)
        self.assertEqual(summary["class_output_shape_mismatches"], ["model.26.cv3.1.2.weight", "model.26.cv3.2.2.weight"])

    def test_unexpected_transfer_mismatch_fails_fast(self):
        source = {
            "model.1.weight": torch.ones(2),
        }
        target = {
            "model.1.weight": torch.zeros(3),
        }
        with self.assertRaisesRegex(ValueError, "shape mismatches"):
            transfer_state(source, target)

    def test_real_rgb12_to_p2_transfer_preserves_shared_detection_and_repeats_p2_init(self):
        from ultralytics.nn.tasks import DetectionModel
        from ultralytics.utils import YAML

        root = __import__("pathlib").Path(__file__).resolve().parents[1]
        base_yaml = YAML.load(root / "ultralytics/cfg/models/multimodal/rgb-yolo11.yaml")
        p2_yaml = YAML.load(root / "ultralytics/cfg/models/multimodal/rgb-p2-yolo11.yaml")
        base_yaml["scale"] = p2_yaml["scale"] = "s"
        source = DetectionModel(base_yaml, nc=12, ch=3, verbose=False)
        first = DetectionModel(p2_yaml, nc=12, ch=3, verbose=False)
        second = DetectionModel(p2_yaml, nc=12, ch=3, verbose=False)

        first_summary = transfer_yolo11_p2(source, first, seed=17)
        second_summary = transfer_yolo11_p2(source, second, seed=17)
        first_state, second_state = first.state_dict(), second.state_dict()

        self.assertFalse(first_summary["class_output_shape_mismatches"])
        for key, value in source.state_dict().items():
            if key.startswith("model.23.cv2.") or key.startswith("model.23.cv3."):
                parts = key.split(".")
                parts[1] = "26"
                parts[3] = str(int(parts[3]) + 1)
                mapped = ".".join(parts)
                self.assertTrue(torch.equal(first_state[mapped], value))
        for key in first_state:
            if key.startswith(("model.25.", "model.26.cv2.0.", "model.26.cv3.0.")):
                self.assertTrue(torch.equal(first_state[key], second_state[key]), key)


if __name__ == "__main__":
    unittest.main()

