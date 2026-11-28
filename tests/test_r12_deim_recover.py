import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import r12_deim_recover as recovery
from r11_deim import write_json


class RecoveryTests(unittest.TestCase):
    def fixture(self,root):
        old=root/'runs/val/mmd-r12-jobs/job-20261127-194144';old.mkdir(parents=True)
        write_json(old/'plan.json',{'kind':'Queue','auto_admit':True,'job_id':'20261127-194144','code_identity':'OLD','after_r10_job_id':'20261127-082551'})
        (old/'exit_code.txt').write_text('80',encoding='utf-8')
        stages={}
        for label in ('rt-views-collect','rt-views-score','deim-L-1024-b2-smoke1'):
            folder=old/label;folder.mkdir();failed=label.startswith('deim')
            stages[label]={'success':not failed,'code':1 if failed else 0,'dir':folder.relative_to(root).as_posix()}
            (folder/'exit_code.txt').write_text('1' if failed else '0',encoding='utf-8')
            write_json(folder/'process.json',{'CleanupOk':True,'ActiveProcessesAfterCleanup':0})
            if failed:(folder/'stderr.log').write_text('yaml_config.py get_rank_batch_size AssertionError: `batch_size` or `total_batch_size` should be choosed one',encoding='utf-8')
        write_json(old/'stages.json',stages)
        rt=old/'rt-views';(rt/'predictions').mkdir(parents=True)
        (rt/'predictions/base.json.gz').write_bytes(b'frozen predictions')
        (rt/'highres1280').mkdir();(rt/'highres1280/candidates.json.gz').write_bytes(b'raw candidates')
        (root/'fixed.py').write_text('# frozen TTA source\n',encoding='utf-8')
        (root/'run_mmd_r12_windows.ps1').write_text("$commonFiles=@('fixed.py')\n$deimFiles=@()\n$rfFiles=@()\n",encoding='utf-8')
        write_json(root/'mmd_r11_deim.json',{'smoke_profiles':[{'id':'L-1024-b2','batch':2}]})
        preflight=root/'runs/val/mmd-r11-deim-preflight/L-1024-b2'
        preflight.mkdir(parents=True)
        write_json(preflight/'effective_config.yml',{'train_dataloader':{'batch_size':2},'val_dataloader':{'batch_size':1}})
        write_json(rt/'score.json',{'baseline_parity':{'passed':True},'images':600,
            'source_sha256':{'fixed.py':recovery.digest(root/'fixed.py')},
            'prediction_sha256':{'base.json.gz':recovery.digest(rt/'predictions/base.json.gz')},
            'extra_views':{'highres1280':{'candidate_sha256':recovery.digest(rt/'highres1280/candidates.json.gz')}}})
        return old

    def test_successor_preserves_old_evidence_and_reuses_only_rt_stages(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);old=self.fixture(root)
            before={p.relative_to(old).as_posix():recovery.digest(p) for p in old.rglob('*') if p.is_file()}
            result=recovery.recover('20261127-194144','20261127-235901',root)
            new=old.parent/'job-20261127-235901'
            self.assertEqual(json.loads((new/'plan.json').read_bytes())['code_identity'],recovery.code_identity(root))
            self.assertEqual(set(json.loads((new/'stages.json').read_bytes())),{'rt-views-collect','rt-views-score'})
            self.assertEqual(before,{p.relative_to(old).as_posix():recovery.digest(p) for p in old.rglob('*') if p.is_file()})
            self.assertEqual(result['old_smoke_checkpoint_count'],0)
            self.assertFalse((new/'rt-views').exists())
            self.assertTrue((root/'runs/val/mmd-r11-deim-preflight/L-1024-b2-before-loader-batch-fix-20261127-194144/effective_config.yml').is_file())

    def test_changed_candidate_stops_without_creating_successor(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);old=self.fixture(root)
            (old/'rt-views/highres1280/candidates.json.gz').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'raw cache changed'):
                recovery.recover('20261127-194144','20261127-235901',root)
            self.assertFalse((old.parent/'job-20261127-235901').exists())

    def test_unexpected_checkpoint_is_preserved_and_rejected(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture(root)
            run=root/'runs/rgbdt/mmd-r12-deim-L-1024-b2-20261127-194144-smoke';run.mkdir(parents=True)
            checkpoint=run/'last.pth';checkpoint.write_bytes(b'preserve')
            with self.assertRaisesRegex(ValueError,'Unexpected checkpoint'):
                recovery.recover('20261127-194144','20261127-235901',root)
            self.assertEqual(checkpoint.read_bytes(),b'preserve')

    def test_transform_failure_successor_keeps_inherited_rt_and_fixed_preflight(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);old=self.fixture(root)
            recovery.recover('20261127-194144','20261127-201052',root)
            source=old.parent/'job-20261127-201052'
            stages=json.loads((source/'stages.json').read_bytes())
            failed=source/'deim-L-1024-b2-smoke1';failed.mkdir()
            (source/'exit_code.txt').write_text('80',encoding='utf-8')
            (failed/'stderr.log').write_text('coco_dataset.py container.py torchvision/transforms/v2/_transform.py NotImplementedError',encoding='utf-8')
            write_json(failed/'process.json',{'CleanupOk':True,'ActiveProcessesAfterCleanup':0})
            stages['deim-L-1024-b2-smoke1']={'success':False,'code':1,'dir':failed.relative_to(root).as_posix()}
            write_json(source/'stages.json',stages)
            folder=root/'runs/val/mmd-r11-deim-preflight/L-1024-b2';folder.mkdir()
            write_json(folder/'effective_config.yml',{'train_dataloader':{'total_batch_size':2},'val_dataloader':{'total_batch_size':1}})
            before=recovery.digest(source/'stages.json')
            result=recovery.recover('20261127-201052','20261127-235902',root,failure='transform-api')
            self.assertEqual(result['rt_artifacts'],str(old/'rt-views'))
            self.assertEqual(result['failure'],'transform-api')
            self.assertEqual(before,recovery.digest(source/'stages.json'))
            self.assertTrue((folder.parent/'L-1024-b2-before-transform-api-fix-20261127-201052/effective_config.yml').is_file())


if __name__=='__main__':unittest.main()
