"""CPU-only. Put the repo root and formal-scripts-07 (or research/ecdet_x) on PYTHONPATH."""
from unittest import TestCase, main
from unittest.mock import patch

import torch
from torch import nn

import s0


class S0Tests(TestCase):
    def test_batch_only_and_exception_restore(self):
        bn = nn.BatchNorm2d(1)
        model = nn.Sequential(bn, nn.Dropout(p=1)).eval()
        saved = {k: v.clone() for k, v in model.state_dict().items()}
        x = torch.tensor([0., 6.]).reshape(2, 1, 1, 1)
        with torch.inference_mode():
            with s0.bn_only({"bn": bn}):
                self.assertFalse(model.training or model[1].training)
                torch.testing.assert_close(model(x).flatten(), torch.tensor([-1., 1.]))
                self.assertFalse(bn.track_running_stats)
            with self.assertRaisesRegex(ValueError, "stop"):
                with s0.bn_only({"bn": bn}, {"bn": (torch.tensor([3.]), torch.tensor([9.]))}):
                    torch.testing.assert_close(model(x).flatten(), torch.tensor([-1., 1.]))
                    raise ValueError("stop")
        self.assertTrue(not bn.training and bn.track_running_stats)
        for k, v in model.state_dict().items():
            torch.testing.assert_close(v, saved[k], rtol=0, atol=0)

    def test_population_and_heterogeneous_batch_sizes(self):
        bn = nn.BatchNorm2d(2).eval()
        x = torch.arange(24.).reshape(3, 2, 2, 2)
        with torch.inference_mode():
            p = s0.collect({"bn": bn}, [(x[:2], None), (x[2:], None)], bn)
            a, b, jitter, _ = s0.merge(p["bn"], bn.eps)
            v, m = torch.var_mean(x.double(), dim=(0, 2, 3), correction=0)
            torch.testing.assert_close(a, m)
            torch.testing.assert_close(b, v)
            self.assertTrue((jitter > 0).all())
            self.assertEqual(len(bn._forward_pre_hooks), 0)
            self.assertEqual(bn.num_batches_tracked.item(), 0)

    def test_pairs(self):
        a, b = s0.order(600)
        self.assertEqual(sorted(a), sorted(b))
        self.assertEqual(a[::2], b[::2])
        self.assertTrue(all(i != j for i, j in zip(a[1::2], b[1::2])))

    def test_partner_control(self):
        a = {"mAP50-95": .56, "by_iou": {"0.75": .59, "0.90": .26, "0.95": .13}}
        self.assertEqual(s0.check_partner_control(a, a), [0] * 4)
        for b in [dict(a, **{"mAP50-95": .562}),
                  dict(a, by_iou={**a["by_iou"], "0.95": .128})]:
            with self.assertRaises(RuntimeError):
                s0.check_partner_control(a, b)

    def test_budget_and_lock(self):
        s0.check_budget(20, 1300, 380)
        for args in [(901, 1200, 500), (30, 6145, 500), (45, 1200, 901)]:
            with self.assertRaises(RuntimeError):
                s0.check_budget(*args)
        with patch.dict("os.environ", {}, clear=True), self.assertRaises(KeyError):
            s0.run(None)

    def test_actual_adapter_nms_scorer_and_tie_order(self):
        # Synthetic postprocessor output. Image 1 TP and image 2 FP with identical score.
        ann = dict(images=[dict(id=i, width=80, height=40) for i in [1, 2]],
                   annotations=[dict(image_id=1, category_id=0, bbox=[0, 0, 20, 30])])

        def post(raw, sizes):
            self.assertEqual(sizes.tolist(), [[80, 40], [80, 40]])
            return [dict(labels=torch.tensor([0, 0]), boxes=torch.tensor([[0., 0., 20., 30.]]*2),
                         scores=torch.tensor([0.9, 0.8])) for _ in range(2)]

        def score(ids):
            loader = [(None, [dict(image_id=torch.tensor(i), orig_size=torch.tensor([80, 40])) for i in ids])]
            return s0.evaluate(loader, ann, lambda _: dict(pred_logits=torch.zeros(2),
                                                          pred_boxes=torch.zeros(2)), post)

        self.assertEqual(score([1, 2]), score([2, 1]))
        self.assertAlmostEqual(score([1, 2])["mAP50-95"], 100/101/12)


if __name__ == "__main__":
    main()
