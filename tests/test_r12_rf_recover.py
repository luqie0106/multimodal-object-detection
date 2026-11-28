import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import r12_rf_recover as recovery
from r11_deim import write_json


class RFRecoveryTests(unittest.TestCase):
    def fixture(self,root):
        source='20261127-205630';profile='L-1024-b2'
        old=root/f'runs/val/mmd-r12-jobs/job-{source}';old.mkdir(parents=True)
        (root/'run_mmd_r12_windows.ps1').write_text("$commonFiles=@('run_mmd_r12_windows.ps1','fixed.py')\n$deimFiles=@('deim.py')\n$rfFiles=@('r12_rfdetr.py','r12_rf_runtime.py','mmd_r12_rfdetr.json')\n",encoding='utf-8')
        for name in ('fixed.py','deim.py','r12_rfdetr.py','r12_rf_runtime.py','mmd_r12_rfdetr.json'):(root/name).write_text('# current '+name,encoding='utf-8')
        identity=recovery.previous_identity(root)
        write_json(old/'plan.json',{'kind':'Queue','auto_admit':True,'job_id':source,'code_identity':identity,'after_r10_job_id':'20261127-082551'})
        (old/'exit_code.txt').write_text('80',encoding='utf-8')
        stages={}
        for label,code in (('rt-views-collect',0),('rt-views-score',0),
                (f'deim-{profile}-smoke1',75),(f'deim-{profile}-smoke2',75),
                (f'deim-{profile}-preview',0),('rf-M-768-b2-a8-smoke1',1)):
            folder=old/(label+'-123');folder.mkdir()
            stages[label]={'success':not label.startswith('rf-'),'code':code,'dir':folder.relative_to(root).as_posix()}
            (folder/'exit_code.txt').write_text(str(code),encoding='utf-8')
            write_json(folder/'process.json',{'CleanupOk':True,'ActiveProcessesAfterCleanup':0})
            if label.startswith('rf-'):(folder/'stderr.log').write_text('ValueError: Nonfinite or non-FP32 resumable tensor: callbacks.ModelCheckpoint{}.kth_value torch.float32',encoding='utf-8')
        write_json(old/'stages.json',stages)
        for name in ('runs/data/mmd-r11-coco/manifest.json','weights/pretrained/deim/registry.json'):
            file=root/name;file.parent.mkdir(parents=True,exist_ok=True);write_json(file,{'fixed':True})
        preview=old/f'deim-{profile}-preview';preview.mkdir()
        (preview/'candidates.json.gz').write_bytes(b'24 raw preview')
        checkpoint={'completed_epochs':2,'checkpoint_sha256':'unchanged-deim-full-checkpoint'}
        report={'images':24,'checkpoint_sha256':checkpoint['checkpoint_sha256'],'candidate_sha256':recovery.digest(preview/'candidates.json.gz')}
        write_json(preview/'report.json',report)
        marker={'profile':profile,'job_id':source,'run':'original-deim-smoke','checkpoint':checkpoint,'preview':report,
            'identity':':'.join((identity,profile,recovery.digest(root/'runs/data/mmd-r11-coco/manifest.json').upper(),recovery.digest(root/'weights/pretrained/deim/registry.json').upper()))}
        write_json(old/'deim-admission.json',marker)
        rt=old/'rt-views';(rt/'predictions').mkdir(parents=True);(rt/'highres1280').mkdir()
        (rt/'predictions/base.gz').write_bytes(b'predictions');(rt/'highres1280/candidates.json.gz').write_bytes(b'raw')
        write_json(rt/'score.json',{'images':600,'baseline_parity':{'passed':True},
            'source_sha256':{'fixed.py':recovery.digest(root/'fixed.py')},
            'prediction_sha256':{'base.gz':recovery.digest(rt/'predictions/base.gz')},
            'extra_views':{'highres1280':{'candidate_sha256':recovery.digest(rt/'highres1280/candidates.json.gz')}}})
        return old,checkpoint

    def test_successor_retains_original_evidence_and_deim_without_smoke_replay(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);old,checkpoint=self.fixture(root)
            before={p.relative_to(old).as_posix():recovery.digest(p) for p in old.rglob('*') if p.is_file()}
            with patch.object(recovery,'inspect_deim',return_value=checkpoint) as inspect:
                result=recovery.recover('20261127-205630','20261127-235901',root)
            inspect.assert_called_once_with(root,'original-deim-smoke','L-1024-b2')
            new=old.parent/'job-20261127-235901'
            self.assertEqual(set(json.loads((new/'stages.json').read_bytes())),{'rt-views-collect','rt-views-score'})
            marker=json.loads((new/'deim-admission.json').read_bytes())
            self.assertTrue(marker['identity'].startswith(recovery.code_identity(root)+':'))
            self.assertEqual(marker['checkpoint'],checkpoint)
            self.assertEqual(before,{p.relative_to(old).as_posix():recovery.digest(p) for p in old.rglob('*') if p.is_file()})
            self.assertEqual(result['verified_deim_checkpoint'],checkpoint)

    def test_unrelated_deim_source_change_blocks_migration(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);old,_=self.fixture(root)
            (root/'deim.py').write_text('# changed DEIM code',encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'source identity'):
                recovery.recover('20261127-205630','20261127-235901',root)
            self.assertFalse((old.parent/'job-20261127-235901').exists())

    def test_checkpoint_or_preview_change_and_unclean_failure_are_rejected(self):
        for change in ('checkpoint','preview','cleanup','rf-payload'):
            with self.subTest(change=change),TemporaryDirectory() as tmp:
                root=Path(tmp);old,checkpoint=self.fixture(root)
                if change=='checkpoint':checkpoint={'completed_epochs':2,'checkpoint_sha256':'changed'}
                if change=='preview':(old/'deim-L-1024-b2-preview/candidates.json.gz').write_bytes(b'changed')
                if change=='cleanup':write_json(old/'rf-M-768-b2-a8-smoke1-123/process.json',{'CleanupOk':False,'ActiveProcessesAfterCleanup':1})
                if change=='rf-payload':
                    run=root/'runs/rgbdt/mmd-r12-rf-M-768-b2-a8-20261127-205630-smoke';run.mkdir(parents=True);(run/'last.ckpt').write_bytes(b'preserve')
                with patch.object(recovery,'inspect_deim',return_value=checkpoint),self.assertRaises(ValueError):
                    recovery.recover('20261127-205630','20261127-235901',root)
                self.assertFalse((old.parent/'job-20261127-235901').exists())

    def test_deim_only_successor_reuses_inherited_rt(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);old,checkpoint=self.fixture(root)
            rt=old/'rt-views';inherited=old.parent/'inherited-rt';rt.rename(inherited)
            write_json(old/'recovery.json',{'rt_artifacts':str(inherited),'source_score_sha256':recovery.digest(inherited/'score.json')})
            with patch.object(recovery,'inspect_deim',return_value=checkpoint):
                recovery.recover('20261127-205630','20261127-235901',root,kind='DEIMOnly')
            new=old.parent/'job-20261127-235901'
            self.assertEqual(json.loads((new/'plan.json').read_bytes())['kind'],'DEIMOnly')
            self.assertEqual(json.loads((new/'recovery.json').read_bytes())['rt_artifacts'],str(inherited))


if __name__=='__main__':unittest.main()
