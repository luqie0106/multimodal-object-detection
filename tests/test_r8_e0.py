from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from e05_competition_eval import Box, CLASSES
from r4b_collect_candidates import digest, save_candidates
import r8_e0 as e


class E0Tests(unittest.TestCase):
    def test_soft_recall_does_not_use_candidates_beyond_official_top100(self):
        gt=Box(0,(.5,.5,.2,.2),.1)
        wrong=Box(1,(.5,.5,.2,.2),.9)
        score=e.metrics({'s':[gt]}, {'s':[wrong]*100+[gt]})
        self.assertEqual(score['soft_recall'],0.)
        self.assertEqual(score['mAP50-95'],0.)

    def test_three_variants_keep_f1_member_weights_and_order(self):
        a = Box(0, (.2,.2,.1,.1), .8)
        b = Box(1, (.7,.7,.1,.1), .9)
        members = {'r0_1024': {'s':[a]}, 'other': {'s':[a]}}
        with patch.object(e, 'fuse', wraps=e.fuse) as f:
            cases=e.fusion_cases(['s'], list(members), [1,.5], members, {'s':[b]})
        self.assertEqual(list(cases), ['F1', *e.VARIANTS])
        self.assertEqual([c.args[2] for c in f.call_args_list], [[1,.5],[1,.5],[1,.5,1],[1,.5,.5]])
        self.assertEqual(f.call_args_list[1].args[0], [[b],[a]])
        self.assertTrue(all(len(bs)<=100 for rows in cases.values() for bs in rows.values()))

    def test_geometric_coverage_does_not_masquerade_as_one_to_one(self):
        a=Box(0,(.5,.5,.2,.2),.8)
        result=e.complement({'s':[a,a]}, {'s':[]}, {'s':[a]})
        self.assertEqual(result['greedy_one_to_one']['0.75']['new_gt'],1)
        self.assertEqual(result['geometric_gt_coverage']['0.75']['new_gt'],2)
        self.assertEqual(result['greedy_one_to_one']['0.75']['recovery_fraction'],.5)
        empty=e.complement({'s':[a]}, {'s':[a]}, {'s':[a]})
        self.assertIsNone(empty['greedy_one_to_one']['0.75']['recovery_fraction'])

    def test_pool_excludes_all_reference_members_and_filters_confidence(self):
        a=Box(0,(.5,.5,.2,.2),.1)
        members={n:{'s':[]} for n in (*e.POOL,*e.REFERENCES)}
        result=e.candidate_protocol({'s':[a]},members,{'s':[a]})
        self.assertFalse(set(result['pool']) & set(result['references']))
        self.assertEqual(result['results']['0.001']['RT']['greedy_one_to_one']['0.75']['new_gt'],1)
        self.assertEqual(result['results']['0.25']['RT']['greedy_one_to_one']['0.75']['new_gt'],0)

    def test_scene_bootstrap_preserves_duplicate_blocks_and_pairs(self):
        a=Box(0,(.5,.5,.2,.2),.8)
        truth={'a':[a], 'b':[a]}; rows={'a':[a], 'b':[a]}
        cases={n:rows for n in ('F1',*e.VARIANTS)}
        result=e.bootstrap(truth,cases,{'a':'g1','b':'g2'},3)
        for n in e.VARIANTS:
            self.assertEqual(result['variants'][n]['mAP50-95']['ci95_pp'],[0.,0.])
        self.assertEqual(result['absent_class_draws']['boat'],3)
        json.dumps(result,allow_nan=False)

    def test_bootstrap_summary_accepts_numpy_scalar_deltas(self):
        # Job 20261126-164916: soft_recall is np.float64, so `delta > 0` is np.bool_, which statistics.mean rejects.
        import numpy as np
        a=Box(0,(.5,.5,.2,.2),.8)
        truth={'a':[a], 'b':[a]}
        cases={n:{'a':[a],'b':[a]} for n in ('F1',*e.VARIANTS)}
        keys=('mAP50-95','mAP50','AP75','AP90','macro9','soft_recall')
        calls=iter(range(10**6))
        def scores(*_):
            call=next(calls); draw, slot = divmod(call, 4)  # per draw: F1, replace-r0-w1, add-w1, add-w0.5
            value={0:0., 1:.2, 2:-.2, 3:.2 if draw % 2 == 0 else -.2}[slot]
            return {k:(np.float32(value) if k=='AP90' else np.float64(value)) for k in keys}
        with patch.object(e,'metrics',side_effect=scores):
            result=e.bootstrap(truth,cases,{'a':'g1','b':'g2'},4)
        expected={'replace-r0-w1':1.,'add-w1':0.,'add-w0.5':.5}
        for n,fraction in expected.items():
            for k in keys:
                got=result['variants'][n][k]['positive_fraction']
                self.assertIs(type(got),float)
                self.assertEqual(got,fraction)
        json.dumps(result,allow_nan=False)

    def test_same_class_subset_uses_intersection_for_both_sides(self):
        a=Box(0,(.5,.5,.2,.2),.8); b=Box(1,a.xywh,.7)
        truth={'n':[a], 's':[a,b]}; cases={'F1':truth,**{n:truth for n in e.VARIANTS}}
        result=e.subset_comparison(truth,cases,{'n'})
        self.assertEqual(result['common_classes'],['person'])
        self.assertEqual(result['subsets']['novel']['scores']['F1']['same_class_macro'],result['subsets']['seen']['scores']['F1']['same_class_macro'])

    def test_add_half_is_included_in_continuation_decision(self):
        d={n:dict.fromkeys(('mAP50-95','mAP50','AP75','AP90','macro9','soft_recall'),0.) for n in e.VARIANTS}
        d['add-w0.5'].update({'mAP50-95':.6,'macro9':.1})
        r={'delta_pp':d,'complement':{'results':{'0.001':{n:{'greedy_one_to_one':{'0.75':{'recovery_fraction':v}}} for n,v in [('RT',.3),('a1024',.1),('b1024',.1)]}}},
           'bootstrap':{'variants':{n:{'mAP50-95':{'ci95_pp':[-.1,.9]}} for n in e.VARIANTS}},
           'same_class_scene_comparison':{'subsets':{'novel':{'scores':{n:{'same_class_macro':.2} for n in ('F1',*e.VARIANTS)}}}}}
        self.assertEqual(e.decide(r)['variants']['add-w0.5'],'continue_exploration')
        self.assertFalse(e.decide(r)['stop_current_recipe'])

    def test_rt_provenance_rejects_overlap_tamper_and_wrong_checkpoint(self):
        with TemporaryDirectory() as tmp:
            run=Path(tmp)/'run'; (run/'data').mkdir(parents=True); (run/'weights').mkdir()
            stems=[f'v{i}' for i in range(600)]
            (run/'data/train.txt').write_text(''.join(f'C:\\data\\t{i}.png\n' for i in range(1400)))
            (run/'data/val.txt').write_text(''.join(f'C:\\data\\{s}.png\n' for s in stems))
            (run/'data/data.yaml').write_text('data')
            (run/'weights/last.pt').write_bytes(b'checkpoint')
            exit_file=Path(tmp)/'exit.txt'; exit_file.write_text('0')
            cache=Path(tmp)/'c.json.gz'; save_candidates(cache,{s:[] for s in stems})
            common={'run':'run','planned_epochs':100,'train_images':1400,'validation_images':600,
                    'split_sha256':{n:digest(run/'data'/n) for n in ('train.txt','val.txt','data.yaml')}}
            done={**common,'completed_epochs':100,'checkpoint_sha256':digest(run/'weights/last.pt')}
            fit={'epochs':100,'imgsz':1024,'batch':2,'amp':True,'val':False,'save':True,'patience':0}
            (run/'r7_rtdetr_complete.json').write_text(json.dumps(done))
            (run/'r7_rtdetr_provenance.json').write_text(json.dumps({**common,'fit':fit}))
            record={'protocol':'r7-rtdetr-candidates-v1','scope':'holdout','preview':False,'images':600,'image_stems':stems,'classes':list(CLASSES),
                    'checkpoint_sha256':done['checkpoint_sha256'],'candidate_sha256':digest(cache),'nms':False,
                    'prediction_options':{'imgsz':1024,'conf':.001,'max_det':300,'batch':1,'half':False,'rect':False}}
            report=Path(tmp)/'report.json'; report.write_text(json.dumps(record))
            e.validate_rt(cache,report,run,exit_file,stems)
            (run/'weights/last.pt').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'last.pt'):
                e.validate_rt(cache,report,run,exit_file,stems)
            (run/'weights/last.pt').write_bytes(b'checkpoint')
            (run/'data/train.txt').write_text((run/'data/train.txt').read_text().replace('t0.png','v0.png'))
            with self.assertRaisesRegex(ValueError,'disjoint'):
                e.validate_rt(cache,report,run,exit_file,stems)

if __name__=='__main__': unittest.main()
