from dataclasses import dataclass
import unittest

from flat_ingress import native_ingress


@dataclass
class Row:
    category: int
    confidence: float


def sample():
    return {
        "width": 50, "height": 50, "raw_query_flat_ids": [4, 16, 17, 29, 31],
        "retained_query_flat_ids": {"FULL": [16, 4, 17, 29, 31]},
        "arms": {"FULL": {"labels": [4, 4, 5, 5, 7],
                          "boxes": [[0, 0, 10, 10], [0, 0, 10, 10], [2, 0, 7, 7],
                                    [2, 0, 7, 7], [49, 2, 52, 8]],
                          "scores": [.90, .90, .0009, .2, .1]}},
    }


def call(z, fake_nms):
    def old_px(t, w, h):
        return [(k, p) for k, p in zip(t["labels"], t["scores"], strict=True) if p >= .001]
    return native_ingress(z, "FULL", px_rows=old_px, unpack=lambda d: {
            s: [Row(*b) for b in rs] for s, rs in d.items()}, nms=fake_nms)


class FlatIdentity(unittest.TestCase):
    def test_equal_boxes_do_not_lose_selected_identity(self):
        raw, ing = call(sample(), lambda xs, _: [xs[1], xs[3], xs[2]])
        self.assertEqual([i for i, r in raw], [16, 4, 29, 31])
        self.assertEqual([i for i, r in ing], [4, 31, 29])

    def test_wrong_class(self):
        z = sample()
        z["arms"]["FULL"]["labels"][0] = 5
        with self.assertRaisesRegex(ValueError, "class identity"):
            call(z, lambda xs, _: xs)

    def test_identical_copies_not_proven(self):
        with self.assertRaisesRegex(ValueError, "changed row objects"):
            call(sample(), lambda xs, _: [Row(r.category, r.confidence) for r in xs])


if __name__ == "__main__":
    unittest.main()
