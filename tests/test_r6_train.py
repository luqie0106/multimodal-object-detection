"""CPU checks for R6 split boundaries and the quality-only loss change."""

from types import SimpleNamespace
import unittest

import torch

from r6_train import blend_assigned_scores, quality_criterion, select_partitions
from ultralytics.utils.loss import v8DetectionLoss


class FixtureDetector(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.parameter = torch.nn.Parameter(torch.zeros(()))
        self.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
        self.model = [SimpleNamespace(stride=torch.tensor([8.0, 16.0, 32.0]), nc=2, reg_max=4)]

    def init_criterion(self):
        return v8DetectionLoss(self)


class R6TrainingTests(unittest.TestCase):
    def test_excludes_legacy_holdout_from_both_fit_and_select(self):
        splits = {"fit": [r"D:\visible\first.jpg", "discard_fit.jpg"],
                  "select": ["second.JPG", "discard_select.jpg"],
                  "evaluate": ["third.jpg", "discard_evaluate.jpg"]}
        chosen, overlap = select_partitions(splits, ["first.jpg", "SECOND.jpg", "third.jpg"])
        self.assertEqual(chosen, {"fit": [splits["fit"][0]], "select": ["second.JPG"]})
        self.assertEqual(overlap, 1)

    def test_blends_true_iou_only_at_nonzero_assigned_class_channels(self):
        truth = torch.tensor([[[0., 0., 10., 10.]] * 4])
        boxes = torch.tensor([[[0., 0., 10., 10.], [0., 0., 5., 10.], [0., 0., 2., 10.], [0., 0., 10., 10.]]],
                             requires_grad=True)
        scores = torch.tensor([[[0.4, 0.], [0., 0.4], [0., 0.], [0., 0.]]])
        foreground = torch.tensor([[True, True, True, False]])
        result = blend_assigned_scores(boxes, truth, scores, foreground, 0.25)
        torch.testing.assert_close(result, torch.tensor([[[0.55, 0.], [0., 0.425], [0., 0.], [0., 0.]]]))
        self.assertFalse(result.requires_grad)
        self.assertEqual(scores[0, 0, 0].item(), torch.tensor(0.4).item())

    def test_full_loss_preserves_assignments_box_dfl_and_regression_gradients(self):
        detector = FixtureDetector()
        stock = detector.init_criterion()
        quality = quality_criterion(detector, 0.25)
        feats = [torch.zeros(1, 1, size, size) for size in (4, 2, 1)]
        boxes = torch.zeros(1, 16, 21, requires_grad=True)
        logits = torch.zeros(1, 2, 21, requires_grad=True)
        preds = dict(feats=feats, boxes=boxes, scores=logits)
        batch = {"batch_idx": torch.tensor([0]), "cls": torch.tensor([1]),
                 "bboxes": torch.tensor([[0.5, 0.5, 0.7, 0.7]])}

        assigned_stock, loss_stock, _ = stock.get_assigned_targets_and_loss(preds, batch)
        assigned_quality, loss_quality, _ = quality.get_assigned_targets_and_loss(preds, batch)
        for baseline, treatment in zip(assigned_stock, assigned_quality):
            torch.testing.assert_close(baseline, treatment, rtol=0, atol=0)
        torch.testing.assert_close(loss_stock[[0, 2]], loss_quality[[0, 2]], rtol=0, atol=0)
        stock_boxes, stock_logits = torch.autograd.grad(loss_stock.sum(), (boxes, logits))
        quality_boxes, quality_logits = torch.autograd.grad(loss_quality.sum(), (boxes, logits))
        torch.testing.assert_close(stock_boxes, quality_boxes, rtol=0, atol=0)
        torch.testing.assert_close(stock_logits[:, 0], quality_logits[:, 0], rtol=0, atol=0)
        self.assertTrue((stock_logits[:, 1] != quality_logits[:, 1]).any())

        empty = {"batch_idx": torch.empty(0), "cls": torch.empty(0), "bboxes": torch.empty(0, 4)}
        torch.testing.assert_close(stock(preds, empty)[0], quality(preds, empty)[0], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
