"""Small production contracts: pre-cap parent, fixed B, resumable views and ZIP formats."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
import r29_astra_production as P
from r24_data import packed,save,read
from r29_astra_core import box,nms,windows,select_views
from make_results_zip import write_archive,check_archive
from r4b_submission import verify_package


class Contracts(unittest.TestCase):
    def test_two_versions_fixed(self):
        r=P.recipes();self.assertEqual([r[v]['local_mode'] for v in r],['A','B'])
        self.assertTrue(all(v['parent_weight']==4 and v['total_weight']==15.5 for v in r.values()))

    def test_enhanced_parent_keeps_pre_top100(self):
        rows=[box(0,[i/120,.1,(i+.4)/120,.11],.5) for i in range(120)]
        views={str(i):dict(accepted=packed({'s':rows if i==3 else []})['s']) for i in range(4)}
        self.assertEqual(len(P.enhanced_parent([],views,[0,1],'A')),120)
        self.assertEqual(len(P.enhanced_parent([],views,[0,1],'B')),0)
        self.assertEqual(P.enhanced_parent(rows,views,[0,1],'B'),nms(rows,.7))

    def test_selector_before_local_predictions(self):
        cfg=read('r29_astra_protocol.json');im=Image.fromarray(np.random.default_rng(29).integers(0,255,(360,640,3),dtype=np.uint8))
        selected=select_views(im,[],cfg)['selected']
        self.assertEqual(selected,select_views(im,[],cfg)['selected'])
        self.assertEqual(len(set(selected)),2);self.assertEqual(windows(im.size,cfg)[0],[0,0,400,225])

    def test_view_resume_and_tamper(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'view.json.gz';r=dict(binding='frozen',stem='s',view=0,window=[0,0,400,225],raw=[[0,1,1,2,2,.1]]*300,
                accepted=[],counts={'artificial_edge':300})
            r['payload_sha256']=P.view_payload(r);save(p,r)
            self.assertEqual(P.read_view(p,'frozen','s',0,[0,0,400,225]),r)
            r['raw'][0][-1]=.9;save(p,r)
            with self.assertRaises(ValueError):P.read_view(p,'frozen','s',0,[0,0,400,225])

    def test_historical_degenerate_rows_are_not_rewritten(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'raw.json.gz'
            save(p,{'s':[[0,.5,1.,.1,0.,.01],[0,.5,.5,.1,.1,.8]]})
            rows=P.load_bank(p,['s'])['s']
            self.assertEqual(len(rows),2);self.assertEqual(rows[0].xywh[3],0.)

    def test_synthetic_1000_txt_and_code_zip(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);stems=[f'fixture_{i:04}' for i in range(1000)]
            predictions={s:[box(0,[.1,.2,.3,.4],.8)] if i%2 else [] for i,s in enumerate(stems)}
            write_archive(predictions,root/'results.zip');parsed=check_archive(root/'results.zip',stems)
            self.assertEqual(len(parsed),1000);self.assertEqual(sum(map(len,parsed.values())),500)
            files={'script.py':b'print("fixture")\n'}
            files['SHA256.json']=json.dumps({n:dict(bytes=len(b),sha256=P.hashlib.sha256(b).hexdigest()) for n,b in files.items()}).encode()
            for version in ['V12','V13']:
                P.write_project(root/(version+'.zip'),version,files);self.assertEqual(verify_package(root/(version+'.zip'))[0],version)

    def test_two_version_finish_replay_and_resume(self):
        with tempfile.TemporaryDirectory() as td:
            job=Path(td);stems=[f'fixture_{i:04}' for i in range(1000)];ids=['visible/'+s+'.png' for s in stems]
            full={s:[box(0,[.1,.2,.3,.4],.8)] for s in stems};bs=[full]*16
            views={str(i):dict(accepted=packed({'s':[box(0,[.11,.2,.31,.4],.9)]})['s']) for i in range(4)}
            plan={s:dict(selected=[0,1]) for s in stems};a=read('mmd_r29_production_assets.json')
            save(job/'identity.json',{});save(job/'shared/index.json',{})
            (job/'V12').mkdir();(job/'V12/results.partial.zip').write_bytes(b'interrupted archive write')
            mocks=[patch.object(P,'validate_shared',return_value=({},plan)),patch.object(P,'historical',return_value=(a,{},ids,stems)),
                patch.object(P,'banks',return_value=bs),patch.object(P,'views_for',return_value=views),
                patch.object(P,'code_files',return_value={'fixture.py':b'# synthetic contract\n'}),
                patch.object(P,'code_identity',return_value={'fixture.py':P.hashlib.sha256(b'# synthetic contract\n').hexdigest()})]
            for m in mocks:m.start()
            try:
                P.finish(job)
                before={v:(job/v/'results.zip').read_bytes() for v in ['V12','V13']}
                P.finish(job)
                for v in before:
                    self.assertEqual(before[v],(job/v/'results.zip').read_bytes())
                    self.assertTrue(read(job/v/'final_validation.json')['passed'])
                    self.assertEqual(verify_package(job/v/'project_version.zip')[0],v)
            finally:
                for m in reversed(mocks):m.stop()


if __name__=='__main__':unittest.main(verbosity=2)
