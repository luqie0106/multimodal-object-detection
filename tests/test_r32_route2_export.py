"""Run `python -m unittest discover -s tests -p test_r32_route2_export.py -v`. No model, accelerator or Test image reads."""
import contextlib
import copy
import gzip
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import r32_route2_export as E


class NativeContracts(unittest.TestCase):
    def test_archived_frozen_sources_and_manifests(self):
        for n, h in E.FILES.items(): E.checked(E.FROZEN/n, h)
        self.assertEqual(len(E.h600_names()), 600)
        self.assertEqual(E.TEST_NAMES, E.parse_json(E.ROOT/'mmd_r29_production_assets.json')['image_list_sha256'])
        self.assertEqual(E.TEST_ID, E.parse_json(E.ROOT/'mmd_r29_production_assets.json')['test_identity_sha256'])
        for source, p in E.PARENTS.items():
            spec = E.parse_json(E.ROOT/'r31_astra_config.json')['sources'][source]
            self.assertEqual(spec, [f'round{source[1]}/'+p['native_run'], p['h600_sha256'], p['checkpoint_sha256']])

    def test_real_archived_sample_if_available(self):
        for source, p in E.PARENTS.items():
            path = E.ROOT/f"runs/research/route2-import/round{source[1]}/{p['native_run']}.json.gz"
            if not path.exists(): path = E.ROOT/f"runs/research/mmd-r31-astra/input/round{source[1]}/{p['native_run']}.json.gz"
            if not path.exists(): self.skipTest('Archived Train2000 candidates are not shipped in Git')
            sample = E.h600_reference(source, path)
            self.assertEqual(sum(map(len, sample.values())), 2400 if source == 'R6' else 2365)
            for v in sample.values(): E.rows_ok(v)

    def test_explicit_r7_snapshot_required_before_io_and_safe_target(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); target = 'engine/layers/block.py'; dest = root/target
            dest.parent.mkdir(parents=True); dest.write_bytes(b'torch._dynamo.config.example = 1\n'); original = E.sha(dest)
            snapshot = root/'snapshot.py'; snapshot.write_bytes(b'if hasattr(torch._dynamo.config,"example"):\n    torch._dynamo.config.example = 1\n'); expected = E.sha(snapshot)
            for t, h in [('../block.py', expected), ('engine/../block.py', expected), (target, 'f'*64),
                         ('engine/missing.py', expected), ('engine\\layers\\block.py', expected)]:
                with self.assertRaises(ValueError): E.server_patch('R7', root, snapshot, t, h)
            with self.assertRaises(ValueError): E.server_patch('R6', root, snapshot, target, expected)
            self.assertEqual(E.server_patch('R7', root, snapshot, target, expected),
                             dict(target=target, upstream_sha256=original, server_sha256=expected))
            self.assertEqual(dest.read_bytes(), snapshot.read_bytes())
            with self.assertRaises(ValueError): E.server_patch('R7', root, snapshot, target, expected)
            snapshot.write_bytes(b'@@ -1,1 +1,1 @@\n')
            with self.assertRaises(SyntaxError): E.server_patch('R7', root, snapshot, target, E.sha(snapshot))
            self.assertEqual(E.sha(dest), expected)
        with patch.object(E, 'parity') as f, contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            E.main('parity --source R7 --h600 y --train-root y --checkpoint y --archive y --archive-sha256 y --out y'.split())
        f.assert_not_called()

    def test_conversion_and_native_ties_no_threshold(self):
        boxes = [[-1, 10, 120, 60], [70, 10, 80, 30], [4, -20, 60, -2]] + [[10, 2, 30, 4]]*297
        rows = E.native_rows([11, 0]+[2]*298, boxes, [.5, .5]+[.000001]*298, 100, 50)
        self.assertEqual(len(rows), 299)
        self.assertEqual(rows[0], [11, .5, .6, 1., .8, .5]); self.assertEqual(rows[1][0], 0)
        self.assertEqual(rows[-1][-1], .000001)
        with self.assertRaises(ValueError): E.native_rows([1], boxes[:1], [.8], 100, 50)
        boxes[2][1] = float('nan')
        with self.assertRaises(ValueError): E.native_rows([2]*300, boxes, [.1]*300, 100, 50)

    def test_native_gate_checks_rank_and_frozen_abs_error(self):
        rows = [[2, .3, .3, .1, .2, .5], [5, .6, .4, .4, .5, .5]]
        close = copy.deepcopy(rows); close[0][1] += 8e-5; close[0][5] += 6e-5
        rec = E.compare_rows(close, rows)
        self.assertEqual(rec['rank_mapping'], [0, 1]); self.assertEqual(rec['swaps'], [])
        self.assertAlmostEqual(rec['max_abs_score'], 6e-5); self.assertAlmostEqual(rec['max_abs_xywh'], 8e-5)
        self.assertEqual(rec['max_abs_by_coord'], [rec['max_abs_xywh'], 0., 0., 0.])
        for k in range(1, 6):
            changed = copy.deepcopy(rows); changed[0][k] += .000101
            with self.subTest(k=k), self.assertRaisesRegex(ValueError, 'No compatible'): E.compare_rows(changed, rows)
        with self.assertRaisesRegex(ValueError, 'row count'): E.compare_rows(rows[:1], rows)
        changed = copy.deepcopy(rows); changed[1][0] = 2
        with self.assertRaisesRegex(ValueError, 'No compatible'): E.compare_rows(changed, rows)

    def test_inversions_checked_on_both_sides_and_interior_pairs(self):
        # One class, unrelated boxes. Every row's score change is in bounds in all cases.
        r = [[2, x, .4, .1, .2, .5] for x in (.2, .4, .6)]
        a = copy.deepcopy(r[::-1]); a[1][1] += 8e-5
        a[0][5] += 4e-5; a[2][5] -= 4e-5
        rec = E.compare_rows(a, r)
        self.assertEqual(rec['rank_mapping'], [2, 1, 0])
        self.assertEqual([s[:2] for s in rec['swaps']], [[0, 1], [0, 2], [1, 2]])
        self.assertAlmostEqual(rec['swaps'][1][2], 8e-5); self.assertEqual(rec['swaps'][1][3], 0.)
        a[0][5] += 3e-5  # Adjacent gaps still pass, but the inverted outer pair fails.
        for x, y in ((a, r), (r, a)):
            with self.assertRaisesRegex(ValueError, 'Material inversion'): E.compare_rows(x, y)

    def test_displacement_is_not_transitive_through_near_ties(self):
        r = [[k, .4, .4, .1, .2, .5 + (3-k)*4e-5] for k in range(4)]
        a = [r[k][:5]+[.50006] for k in (2, 0, 3, 1)]
        # Every inverted pair passes on both sides; the overlap joins all four ranks,
        # whose reference score span is 1.2e-4. Swapping the inputs tests the other span.
        for x, y in ((a, r), (r, a)):
            with self.assertRaisesRegex(ValueError, 'Drifting'): E.compare_rows(x, y)
        # Two independent swaps in distant score ranges are fine, even without a fixed rank between.
        for row, s in zip(r, (.8, .8, .5, .5)): row[5] = s
        a = [r[k] for k in (1, 0, 3, 2)]
        self.assertEqual([c['first_rank'] for c in E.compare_rows(a, r)['clusters']], [0, 2])

    def test_duplicate_miss_ambiguous_and_forced_rematch(self):
        box = [0, .3, .3, .1, .2, .5]; other = [1, .6, .4, .4, .5, .5]
        self.assertEqual(E.compare_rows([box, box], [box, box])['rank_mapping'], [0, 1])
        with self.assertRaisesRegex(ValueError, 'No compatible'):
            E.compare_rows([box, box], [box, other])  # missing identity, same total length
        with self.assertRaisesRegex(ValueError, 'Ambiguous'):
            E.compare_rows([other, box, box], [box, box, other])  # two possible bijections
        shifted = box.copy(); shifted[1] += .00015
        midpoint = box.copy(); midpoint[1] += .000075  # could map to either box
        self.assertEqual(E.compare_rows([midpoint, box], [box, shifted])['rank_mapping'], [1, 0])

    def test_all_eight_raw_outputs_and_receipt_validation_without_sidecar(self):
        names = E.h600_names()[::75]
        rows = [[k%12, .2+k*.001, .4, .1, .2, .5] for k in range(300)]
        reference = {n: rows for n in names}; actual = copy.deepcopy(reference)
        actual[names[0]] = [rows[1], rows[0], *rows[2:]]
        key = E.fp({n:E.fp(v) for n,v in reference.items()})
        with tempfile.TemporaryDirectory() as td, patch.dict(E.PARENTS['R6'], sample_hashes=key):
            root = Path(td)/'Train2000'; root.mkdir()
            prov = dict(contract=E.contract('R6'), adapter_sha256=E.sha(E.__file__), loaded_ema_sha256='a'*64,
                        archive_sha256='d44c292aa6994743f4ae0e5e4ed90e91cf073b0c820354b713063feb466e5c81', r7_server_patch=None,
                        runtime=dict(device='cpu', **dict.fromkeys(('python','platform','torch','torchvision','pillow','numpy','hardware'), 'fixture')))
            a = SimpleNamespace(source='R6', h600=None, train_root=root, out=root.parent/'receipt.json')
            calls = []
            def predict(name, _):
                calls.append(name); return actual[name]
            with patch.object(E, 'h600_reference', return_value=reference), \
                    patch.object(E, 'read_pair', side_effect=lambda _, n: ([n, b'ir'], ['a'*64, 'b'*64])), \
                    patch.object(E, 'detector', side_effect=lambda _: contextlib.nullcontext((predict, prov))):
                E.parity(a); self.assertEqual(calls, names)
                receipt = E.parse_json(a.out); bank = a.out.with_suffix('.actual.json')
                self.assertEqual(receipt['actual_bank_sha256'], E.sha(bank))
                self.assertEqual(list(E.parse_json(bank)), names); self.assertEqual(E.parse_json(bank), actual)
                # Receiver has only a receipt; bank is separately staged for joint replay.
                bank.unlink(); E.validate_parity('R6', receipt)
                for k, value in [('reference_rows_sha256','e'*64), ('rank_mapping',[0]*300), ('swaps',[]),
                                 ('max_abs_by_coord',[0., 0., 2e-4, 0.]), ('clusters',[])]:
                    bad = copy.deepcopy(receipt); bad['sample'][names[0]][k] = value
                    with self.subTest(k=k), self.assertRaises(ValueError): E.validate_parity('R6', bad)
                bad = copy.deepcopy(receipt); bad['sample'][names[0]]['clusters'][0]['actual_scores'][0] += .0002
                with self.assertRaises(ValueError): E.validate_parity('R6', bad)
                for k, value in [('schema','mmd-r32-route2-native-h600-v1'), ('actual_bank_sha256',''), ('rtol',1e-8)]:
                    with self.subTest(k=k), self.assertRaises(ValueError): E.validate_parity('R6', {**receipt,k:value})
                with self.assertRaisesRegex(ValueError, 'fresh'): E.parity(a)
                a.out = root.parent/'failure.json'; calls.clear()
                actual[names[0]] = rows[:-1]; actual[names[3]] = [rows[0], *rows[:-1]]
                with self.assertRaisesRegex(ValueError, 'H600 parity failed'): E.parity(a)
                self.assertEqual(calls, names); refused = E.parse_json(a.out)
                self.assertIs(refused['passed'], False)
                self.assertEqual({n for n,v in refused['sample'].items() if 'error' in v}, {names[0], names[3]})
                self.assertEqual(E.parse_json(a.out.with_suffix('.actual.json')), actual)
                with self.assertRaises(ValueError): E.validate_parity('R6', refused)

    def test_resume_after_interrupt_binds_both_inputs_and_receipt(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve(); partial = root/'partial'
            (root/'visible').mkdir(); (root/'infrared').mkdir()
            for folder, data in [('visible', b'vis'), ('infrared', b'ir')]: (root/folder/'x.png').write_bytes(data)
            wanted = [E.digest(b'vis'), E.digest(b'ir')]
            rows = [[3, .5, .5, 1., .5, .8]]
            with self.assertRaises(KeyboardInterrupt): E.image_rows('x.png', wanted, root, partial, 'A', Mock(side_effect=KeyboardInterrupt))
            self.assertFalse((partial/'rows/x.json').exists())
            f = Mock(return_value=rows)
            E.image_rows('x.png', wanted, root, partial, 'A', f); f.assert_called_once_with(b'vis', b'ir')
            with patch.object(E, 'read_pair', side_effect=AssertionError('duplicate forward')):
                self.assertEqual(E.image_rows('x.png', wanted, root, partial, 'A', f), rows)
                for hashes, binding in [(wanted, 'B'), ([wanted[0], '0'*64], 'A')]:
                    with self.assertRaises(ValueError): E.image_rows('x.png', hashes, root, partial, binding, f)
            record = E.parse_json(partial/'rows/x.json'); record['rows'][0][-1] = .4
            E.save(partial/'rows/x.json', record)
            with self.assertRaises(ValueError): E.image_rows('x.png', wanted, root, partial, 'A', f)
            (partial/'rows/x.json').unlink(); (root/'infrared/x.png').write_bytes(b'other')
            with self.assertRaises(ValueError): E.image_rows('x.png', wanted, root, partial, 'A', f)
            self.assertEqual(f.call_count, 1)

    def test_external_requires_contract_receipt_raw_depth_exact_names_and_pair_evidence(self):
        with tempfile.TemporaryDirectory() as td:
            source = 'R6'; d = Path(td)/'src'; d.mkdir()
            names = {'a.png': ['a'*64, 'b'*64], 'b.png': ['c'*64, 'd'*64]}
            bank = {Path(n).stem: [[0, .5, .5, 1., 1., .5]]*300 for n in names}
            E.put(d/'candidates.json.gz', gzip.compress(E.encoded(bank))); E.save(d/'index.json', E.metadata_for(names, bank))
            prov = dict(contract=E.contract(source), adapter_sha256='6'*64, loaded_ema_sha256='a'*64,
                        archive_sha256='d44c292aa6994743f4ae0e5e4ed90e91cf073b0c820354b713063feb466e5c81', r7_server_patch=None,
                        runtime=dict(device='cuda', **dict.fromkeys(('python','platform','torch','torchvision','pillow','numpy','hardware'), 'fixture')))
            report = {**E.binding(source, prov, None), 'schema':'mmd-r32-route2-external-native-v1',
                      'producer_completed_export':True, 'producer_checkpoint_sha256_verified':True,
                      'producer_rgb_ir_payload_sha256_verified':True, 'candidate_sha256':E.sha(d/'candidates.json.gz'),
                      'index_sha256':E.sha(d/'index.json'), 'rows':600}
            with patch.object(E, 'official', return_value=names):
                E.save(d/'report.json', report); h = E.sha(d/'report.json')
                a = SimpleNamespace(source=source, input=d, out=d.parent/'out', identity=None, report_sha256=h)
                self.assertEqual(E.import_export(a)['report_sha256'], h)
                self.assertEqual(E.validate_export(source, a.out, None, h), report)
                with self.assertRaises(ValueError): E.validate_export(source, d, None, '0'*64)
                changed = copy.deepcopy(report); changed['provenance']['contract']['ir_override'] = 'zero'
                for bad in [changed, {**report,'producer_checkpoint_sha256_verified':False}, {**report,'images':600}]:
                    E.save(d/'report.json', bad)
                    with self.assertRaises(ValueError): E.validate_export(source, d, None, E.sha(d/'report.json'))
                wrong = copy.deepcopy(names); wrong['a.png'][1] = 'f'*64
                E.save(d/'index.json', E.metadata_for(wrong, bank)); E.save(d/'report.json', {**report,'index_sha256':E.sha(d/'index.json')})
                with self.assertRaisesRegex(ValueError, 'per-image'): E.validate_export(source, d, None, E.sha(d/'report.json'))
                for bad_bank in [{'other': bank['a'], 'b': bank['b']}, {k:v[:100] for k,v in bank.items()}]:
                    E.put(d/'candidates.json.gz', gzip.compress(E.encoded(bad_bank)))
                    E.save(d/'report.json', {**report,'candidate_sha256':E.sha(d/'candidates.json.gz'),'rows':sum(map(len,bad_bank.values()))})
                    with self.assertRaises(ValueError): E.validate_export(source, d, None, E.sha(d/'report.json'))

    def test_failed_admission_does_not_touch_test(self):
        bad = SimpleNamespace(authorize_production=True, source='R7', parity='missing', parity_sha256='0'*64)
        with patch.object(E, 'official', side_effect=AssertionError), patch.object(E, 'detector', side_effect=AssertionError):
            with self.assertRaises(ValueError): E._collect(bad)

    def test_interruption_during_final_publish_and_reuse(self):
        # Test directory is synthetic; both metadata and native forward are fixtures.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve(); sample_root = root/'Test1000'
            for d in ('visible', 'infrared'):
                (sample_root/d).mkdir(parents=True); (sample_root/d/'a.png').write_bytes(d.encode())
            names = {'a.png':[E.digest(v.encode()) for v in ('visible','infrared')]}
            out = root/'cache/R6'; a = SimpleNamespace(source='R6', authorize_production=True, out=out, test_root=sample_root,
                                                     identity='unused', parity=root/'parity.json')
            prov = {'contract':E.contract('R6')}; E.save(a.parity, {'provenance':prov}); a.parity_sha256=E.sha(a.parity)
            pred = Mock(return_value=[[0,.5,.5,1.,1.,.7]]*300)
            def die_before_rename(stage, dest):
                done = E.parse_json(out.with_name('R6.partial')/'complete.json')
                self.assertEqual(E.sha(stage/'report.json'), done['report_sha256'])
                self.assertFalse(out.exists()); raise KeyboardInterrupt
            with patch.object(E,'official',return_value=names), patch.object(E,'validate_parity'), patch.object(E,'validate_provenance'), \
                    patch.object(E,'detector',side_effect=lambda _: contextlib.nullcontext((pred,prov))):
                with patch.object(Path,'rename',die_before_rename), self.assertRaises(KeyboardInterrupt): E.collect(a)
                self.assertEqual(pred.call_count,1)
                result=E.collect(a); self.assertEqual(result['report_sha256'], E.sha(out/'report.json')); self.assertEqual(pred.call_count,1)
                with patch.object(E,'detector',side_effect=AssertionError('reused completed model should not be built')):
                    self.assertEqual(E.collect(a), result)
                E.save(out/'report.json', {})
                with self.assertRaisesRegex(ValueError,'different bytes'): E.collect(a)


if __name__ == '__main__': unittest.main()
