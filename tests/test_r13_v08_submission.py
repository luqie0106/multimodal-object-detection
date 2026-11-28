"""Targeted CPU checks for frozen V08 head, cache boundary and replay contracts."""
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from e05_competition_eval import Box
from make_results_zip import write_archive
import r13_v08_submission as app


class V08Tests(unittest.TestCase):
    def test_frozen_weights_and_independent_class_nms(self):
        y=[[Box(0,(.5,.5,.1,.1),.8)] for _ in range(12)]
        rt=[Box(1,(.5,.5,.1,.1),.7)];deim=[Box(2,(.5,.5,.1,.1),.6)]
        weights=[.5,1,.5,1,1,.5,1,2,1,1,.5,1]
        with patch.object(app,'nms',side_effect=lambda rows,t:rows) as clean,patch.object(app,'fuse',return_value=[]) as f:
            app.fused(y,weights,rt,deim)
        self.assertEqual([c.args for c in clean.call_args_list],[(rt,.7),(deim,.7)])
        self.assertEqual(f.call_args.args,([*y,rt,deim],.75,[*[w*7/11 for w in weights],4,4]))
        self.assertAlmostEqual(sum(f.call_args.args[2]),15)
        self.assertEqual(weights,[.5,1,.5,1,1,.5,1,2,1,1,.5,1])

    def test_native_head_matches_r12_flat_top300_not_argmax(self):
        # Two classes of one query both survive, while all lower ranked pairs do not.
        logits=torch.arange(3600,dtype=torch.float32).reshape(300,12)/10000
        logits[0,3]=.99;logits[0,7]=.98
        boxes=torch.tensor([[.5,.5,.2,.2]]*300)
        rows=app.native_rows(logits,boxes)
        values,index=logits.flatten().topk(300)
        self.assertEqual(len(rows),300)
        self.assertEqual([r.category for r in rows],(index%12).tolist())
        self.assertEqual([r.confidence for r in rows],values.tolist())
        self.assertEqual([r.category for r in rows[:2]],[3,7])
        with self.assertRaisesRegex(ValueError,'shape'):
            app.native_rows(logits[:299],boxes)

    def test_cache_rejects_holdout_and_wrong_class_without_inference(self):
        with TemporaryDirectory() as tmp:
            a=SimpleNamespace(deim_cache=Path(tmp));stems=[f'{i:08d}' for i in range(1000)]
            (a.deim_cache/'report.json').write_text(json.dumps({'scope':'holdout'}))
            with self.assertRaisesRegex(ValueError,'identity/semantics'):
                app.native_cache(a,{},stems,'hash')
            raw={s:[] for s in stems};raw[stems[0]]=[[1.5,.5,.5,.1,.1,.8]]
            cache=a.deim_cache/'candidates.json.gz';cache.write_bytes(gzip.compress(json.dumps(raw).encode()))
            with self.assertRaisesRegex(ValueError,'class/row'):app.read_native(cache,stems)

    def test_completed_cache_resume_does_not_load_deim_or_cuda(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'test_ids.json').write_text(json.dumps(['visible/a.jpg']))
            a=SimpleNamespace(deim_cache=root,v06_result=root,dataset=Path('unused'))
            with patch.object(app,'recipe'),patch.object(app,'deim_identity',return_value={}), \
                 patch.object(app,'inputs',return_value=([SimpleNamespace(stem='a')],'hash')), \
                 patch.object(app,'native_cache',return_value=({},{})) as check, \
                 patch('torch.cuda.init',side_effect=AssertionError('CUDA must not initialize')):
                app.collect(a)
            check.assert_called_once()

    def test_independent_replay_detects_a_valid_but_wrong_zip(self):
        with TemporaryDirectory() as tmp:
            a=SimpleNamespace(result_dir=Path(tmp),stop_file=None)
            good=Box(0,(.5,.5,.1,.1),.9);bad=Box(0,(.5,.5,.1,.1),.8)
            write_archive({'a':[bad]},a.result_dir/'results.zip')
            specs=[{'channel':'raw','weight':1}]
            sources=({}, {'raw':{'a':[good]}},['a'],['a'],'hash',{}, {'a':[good]}, {}, {'a':[good]})
            with patch.object(app,'verify'),patch.object(app,'sources',return_value=sources), \
                 patch.object(app.base.f3,'registration',return_value={'variants':{'F3':{'members':specs}}}), \
                 patch.object(app.base,'candidate_id',side_effect=lambda r:r['channel']),patch.object(app,'fuse',return_value=[good]):
                with self.assertRaisesRegex(ValueError,'Independent V08 replay differs'):app.audit(a)

    def test_pack_resume_verifies_published_results_without_re_fusion(self):
        with TemporaryDirectory() as tmp:
            a=SimpleNamespace(result_dir=Path(tmp))
            with patch.object(app,'verify') as verify,patch.object(app,'fused',side_effect=AssertionError('no re-fusion')):
                app.pack(a)
            verify.assert_called_once_with(a)

    def test_recipe_and_actual_v06_historical_identity_and_dependency_closure(self):
        self.assertEqual(app.recipe()['policy']['total_weight'],15)
        path=Path('runs/val/mmd-r10-rtdetr-full-jobs/job-20261127-082551/F3-RTfull')
        actual=app.base.historical_sources(path,app.V06_PROJECT_SHA256)
        self.assertEqual(actual,json.loads((path/'submission_manifest.json').read_bytes())['code_sha256'])
        files=app.project_sources()
        self.assertIn(app.SOURCE_ARCHIVE,files)
        self.assertIn('r11_deim_setup.py',files)
        self.assertIn('r12_deim_transforms.py',files)
        self.assertEqual(app.sha256(files[app.SOURCE_ARCHIVE]).hexdigest(),app.SOURCE_SHA256)


if __name__=='__main__':unittest.main()
