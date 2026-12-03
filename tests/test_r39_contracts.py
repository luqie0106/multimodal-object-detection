"""Lightweight contracts; actual upstream CPU evidence has its own opt-in entry."""
import gzip
import json
from pathlib import Path
import tempfile
import unittest

from e05_competition_eval import Box
from r4b_collect_candidates import save_candidates
from r39_c4 import native_rows, plan
from r39_assets import ROOT
from types import SimpleNamespace


class R39Contracts(unittest.TestCase):
    def test_native_order_and_wire_geometry(self):
        # Lower score first deliberately: no exact-row sort or NMS belongs here.
        rows = native_rows({'boxes': [[-5, 5, 75, 45], [0, 0, 0, 4], [20, 10, 40, 30]],
                            'labels': [8, 2, 1], 'scores': [.1, .8, .9]}, 100, 50)
        self.assertEqual([r[0] for r in rows], [8, 1])
        for actual, expected in zip(rows, [[8, .375, .5, .75, .8, .1], [1, .3, .4, .2, .4, .9]]):
            for x, y in zip(actual, expected):
                self.assertAlmostEqual(x, y)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'candidates.json.gz'
            save_candidates(path, {'a': [Box(r[0], tuple(r[1:5]), r[5]) for r in rows]})
            with gzip.open(path, 'rt') as f:
                self.assertEqual(json.load(f), {'a': rows})

    def test_reject_nonfinite_or_wrong_class(self):
        for post in ({'boxes': [[0, 0, 1, 1]], 'labels': [12], 'scores': [.5]},
                     {'boxes': [[0, 0, float('nan'), 1]], 'labels': [0], 'scores': [.5]}):
            with self.assertRaises(ValueError):
                native_rows(post, 1, 1)

    def test_batch_admission_keeps_effective16(self):
        for b, acc in ((1, 16), (2, 8), (4, 4), (8, 2)):
            p = plan(SimpleNamespace(config=ROOT/'mmd_r39_c4.json', batch_size=b, accumulate=acc, workers=0))
            self.assertEqual(p['epochs'], 100)
            self.assertEqual(p['imgsz'], 1024)
        for b, acc in ((3, 5), (2, 4), (0, 16)):
            with self.assertRaises(ValueError):
                plan(SimpleNamespace(config=ROOT/'mmd_r39_c4.json', batch_size=b, accumulate=acc, workers=0))


if __name__ == '__main__':
    unittest.main()
