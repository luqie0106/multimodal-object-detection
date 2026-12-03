"""CPU contract checks for portable strong-parent evaluation; no model training."""
import ast
from pathlib import Path
import tempfile
import unittest

import numpy as np

import r38_r39_evaluate as E
import r38_r39_credit as C
from e05_competition_eval import Box, CLASSES
from r9_cpu.util import arr, iou_matrix

ROOT = Path(__file__).resolve().parents[1]


class EvaluationContract(unittest.TestCase):
    def test_frozen_feature_migration(self):
        # Execute the actual historical expressions without Windows research
        # entrypoint side effects, rather than maintain a second test formula.
        tree = ast.parse((ROOT / 'r31_astra.py').read_text())
        funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ('context', 'credit')]
        scope = dict(np=np, arr=arr, iou_matrix=iou_matrix, TS=np.array(C.TS))
        exec(compile(ast.Module(body=funcs, type_ignores=[]), 'r31_astra.py', 'exec'), scope)
        rows = [Box(0, (.5, .5, .2, .2), .9), Box(0, (.51, .5, .2, .2), .8),
                Box(1, (.5, .5, .2, .2), .7)]
        witness = [rows[0], rows[2]]
        expected = np.column_stack([scope['context'](rows), scope['credit'](rows, witness),
                                    scope['credit'](rows, [])]).astype('float32')
        np.testing.assert_array_equal(C.features(rows, witness, []), expected)
        self.assertEqual(C.features([], [], []).shape, (0, 32))

    def test_native_transfer_preserves_neartie_order_without_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            rows = {'a': [Box(3, (.5, .5, .2, .3), .40000001),
                          Box(1, (.6, .6, .1, .1), .40000002)]}
            E.save_bank(p / 'candidates.json.gz', rows)
            report = dict(split='H600', training_images=1400, h600_training_overlap=False,
                          checkpoint_epoch=100, classes=list(CLASSES), images=1, image_stems=['a'],
                          checkpoint_path='/unavailable/on/receiver/final100-ema.pth',
                          checkpoint_sha256='a'*64, candidate_sha256=E.P.sha(p / 'candidates.json.gz'),
                          identity={'model': 'CPU fixture'}, inference={'precision': 'FP32'},
                          candidate_contract={**E.NATIVE_CONTRACT, 'model': 'R38-DEIMv2-X', 'normalization': 'ImageNet'})
            E.P.write(p / 'report.json', report)
            _, actual, receipt = E.export(p, ['a'])
            self.assertEqual(actual, rows)
            self.assertTrue(receipt['candidate_hash_verified'])
            for key, value in [('split', 'Test1000'), ('training_images', 2000),
                               ('h600_training_overlap', True), ('checkpoint_epoch', 93),
                               ('candidate_contract', {**report['candidate_contract'], 'color': 'BGR'}),
                               ('candidate_contract', {**report['candidate_contract'], 'weights': 'BestEMA'})]:
                invalid = {**report, key: value}
                E.P.write(p / 'report.json', invalid)
                with self.assertRaises(ValueError):
                    E.export(p, ['a'])
            E.P.write(p / 'report.json', report)
            (p / 'candidates.json.gz').write_bytes(b'changed transport')
            with self.assertRaises(ValueError):
                E.export(p, ['a'])

    def test_gt_coverage_retention_and_sizes(self):
        precise = Box(0, (.5, .5, .02, .02), .9)
        poor = Box(0, (.5, .5, .03, .03), .8)
        gt = {'a': [precise]}
        new, old = {'a': [precise]}, {'a': [poor]}
        result = E.coverage(gt, {'a': [1000, 1000]}, {'baseline': old, 'add4': old}, old, new, new)
        self.assertEqual(result['by_size']['small']['gt'], 1)
        self.assertEqual(result['new_coverage_retention']['0.9'], {
            'raw_new_vs_input_pool': 1, 'after_nms': 1, 'retained_after_actual_fusion': 0})

    def test_baseline_order_weights_and_folds(self):
        spec = E.P.read(E.DEFAULT_SPEC)
        records = E.baseline_streams(spec)
        self.assertEqual(len(records), 19)
        self.assertEqual(sum(r['weight'] for r in records), 20.5)
        self.assertEqual([r['name'] for r in records[-4:]], ['FullLocal-A', 'R6', 'R7', 'XFinal'])
        folds = E.P.read(E.checked(ROOT, spec['folds']))['folds']
        self.assertEqual(sum(map(len, folds)), 600)
        self.assertEqual(len({r['stem'] for fold in folds for r in fold}), 600)

    def test_fusion_api_uses_oof_head_and_full_streams(self):
        import joblib
        from sklearn.dummy import DummyRegressor
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stems = ['a', 'b']
            banks = {'a': [Box(0, (.3, .3, .1, .1), .9)], 'b': []}
            E.save_bank(root / 'rows.gz', banks)
            rowrec = {'path': 'rows.gz', 'sha256': E.P.sha(root / 'rows.gz')}
            head = DummyRegressor(strategy='constant', constant=.5).fit(np.zeros((2, 32)), [0, 1])
            joblib.dump(head, root / 'head.joblib')
            E.P.write(root / 'folds.json', {'folds': [[{'stem': 'a'}], [{'stem': 'b'}]]})
            hrec = {'path': 'head.joblib', 'sha256': E.P.sha(root / 'head.joblib')}
            spec = {'streams': [{**rowrec, 'name': n, 'weight': 1, 'nms': .7} for n in ('R6', 'R7', 'XFinal')],
                    'heads': [hrec, hrec], 'folds': {'path': 'folds.json', 'sha256': E.P.sha(root / 'folds.json')},
                    'witnesses': ['R6', 'R7'], 'replace_stream': 'XFinal'}
            cases, pool, new, replay = E.fusion(root, spec, stems, banks, True)
            self.assertEqual(set(cases), {'baseline', 'add4', 'replace'})
            self.assertEqual(len(pool['a']), 3)
            self.assertEqual(cases['add4']['b'], [])
            self.assertAlmostEqual(cases['add4']['a'][0].confidence, np.sqrt(.9*.5), places=6)
            production = C.add_parent([banks['a']]*3, [1]*3, banks['a'], banks['a'], banks['a'], head)
            self.assertEqual(production, cases['add4']['a'])

    def test_single_preflight_uses_label_dimension_overrides(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / 'manifest.txt'
            stems = [f'i{i:04d}' for i in range(600)]
            manifest.write_text(''.join(f'C:/datasets/Train2000/visible/{s}.png\n' for s in stems))
            labels = root / 'labels'
            labels.mkdir()
            for i, s in enumerate(stems):
                n = 7 if i < 428 else 6
                (labels / (s + '.txt')).write_text('0 0.5 0.5 0.1 0.1\n' * n)
            coco = root / 'val.json'
            E.P.write(coco, {'images': [{'file_name': s + '.png', 'width': 640, 'height': 360} for s in stems]})
            spec = {'name': 'V16', 'manifest': {'path': 'manifest.txt', 'sha256': E.P.sha(manifest)},
                    'truth': {'path': 'unavailable.gz', 'sha256': 'a'*64},
                    'dimensions': {'path': 'unavailable.json', 'sha256': 'b'*64}}
            receipt = E.check_assets(root, spec, True, labels_dir=labels, dimensions_from_coco=coco)
            self.assertTrue(receipt['passed'])
            self.assertNotIn('unavailable.gz', receipt['verified'])


if __name__ == '__main__':
    unittest.main()
