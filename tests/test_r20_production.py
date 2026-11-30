"""Necessary V10/V11 regression: raw replay, freeze rejection and package recovery."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json,tempfile,unittest
from types import SimpleNamespace
from unittest.mock import patch
import r20_production as m
from e05_competition_eval import Box

class FrozenTests(unittest.TestCase):
    def test_checkpoint_policy_and_inference_are_pinned(self):
        for version,epoch in [('V10',87),('V11',100)]:
            r=m.recipe(version);self.assertEqual(r['deimv2']['checkpoint_epoch'],epoch);self.assertEqual(r['policy']['total_weight'],15.5)
        r=m.recipe('V10');r['policy']['deimv2_weight']=2
        original=m.read
        with patch.object(m,'read',side_effect=lambda p:r if str(p).endswith('mmd_r20_v10.json') else original(p)):
            with self.assertRaises(ValueError):m.recipe('V10')

    def test_official_empty_target_document_and_loader_keep_transform(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);image=root/'non_square.png';Image.new('RGB',(192,108)).save(image)
            doc=m.test_document([image]);self.assertEqual(doc['annotations'],[]);self.assertEqual((doc['images'][0]['width'],doc['images'][0]['height']),(192,108))
            transforms={'ops':[{'type':'Resize','size':[1024,1024]},{'type':'Normalize','mean':[.485,.456,.406]}]}
            cfg=SimpleNamespace(yaml_cfg={'val_dataloader':{'dataset':{'transforms':transforms},'num_workers':2}})
            m.loader_config(cfg,root/'images.json',root)
            self.assertEqual(cfg.yaml_cfg['val_dataloader']['dataset']['transforms'],transforms)
            self.assertEqual(cfg.yaml_cfg['val_dataloader']['total_batch_size'],1)

    def test_historical_raw_candidate_replay_exact_without_rescoring(self):
        import r14_astra_research as old
        d=old.load();job=Path('runs/val/mmd-r15-jobs/job-20261129-003315/deimv2-large-1400')
        for version,tag,name in [('V10','best','addBest_W4'),('V11','final','B')]:
            raw=old.unpack(old.read(job/tag/'candidates.json.gz'));saved=old.unpack(old.read(Path('runs/val/mmd-r20-claude/predictions')/(name+'.json.gz')))
            for s in d['stems']:
                actual=m.fused([d['banks'][c][s] for c in d['yolo']],d['f1_weights'],d['banks']['R'][s],d['banks']['D'][s],d['banks']['F'][s],raw[s])
                self.assertEqual(actual,saved[s],(version,s))

class PackageTests(unittest.TestCase):
    def test_1000_image_package_replay_resume_and_tamper(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);a=m.args(root,'V10',root/'identity.json');a.test_identity.write_text('{}')
            r=m.recipe('V10');specs=m.v09.v08.base.f3.registration()['variants']['F3']['members']
            stems=[f'{i:06}' for i in range(1000)];rows={s:[Box(0,(.5,.5,.2,.2),.8)] for s in stems}
            banks={m.v09.v08.base.candidate_id(v):rows for v in specs}
            data=(None,banks,stems,['visible/'+s+'.png' for s in stems],'imagehash',{},rows,{},rows)
            rep={'candidate_sha256':'fixed'}
            a.cache.mkdir(parents=True);m.dump(a.cache/'report.json',rep)
            patches=[patch.object(m,'base',return_value=(data,rows,{'v09_manifest_sha256':'historical'})),patch.object(m,'read_cache',return_value=(rep,rows)),patch.object(m,'code_identity',return_value={'r20_production.py':'codehash'}),patch.object(m,'source_files',return_value={'r20_production.py':b'code'})]
            for p in patches:p.start();self.addCleanup(p.stop)
            # Replace the mocked code fingerprint with the real fixture fingerprint.
            with patch.object(m,'code_identity',return_value={'r20_production.py':m.sha256(b'code').hexdigest()}):
                m.pack(a);m.audit(a);m.project(a);m.final(a)
                before=(a.result_dir/'results.zip').read_bytes();m.pack(a);self.assertEqual((a.result_dir/'results.zip').read_bytes(),before)
                self.assertEqual(m.read(a.result_dir/'final_validation.json')['images'],1000)
                self.assertEqual(m.verify_package(a.result_dir/'project_version.zip')[0],'V10')
                (a.result_dir/'fused_predictions.json.gz').write_bytes(b'changed')
                with self.assertRaises(ValueError):m.verify(a)

if __name__=='__main__':unittest.main()
