import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from e05_competition_eval import Box
from r4b_collect_candidates import save_candidates,digest
from make_results_zip import write_archive
import r8_yolo26_gate as gate

class GateTests(unittest.TestCase):
    def test_letterbox_inverse_and_normalization_match_known_original_boxes(self):
        import torch
        from ultralytics.utils.ops import scale_boxes
        for height,width in ((360,640),(640,360)):
            original=[.1*width,.1*height,.5*width,.5*height]
            ratio=min(1024/height,1024/width)
            pad_x=(1024-width*ratio)/2;pad_y=(1024-height*ratio)/2
            padded=torch.tensor([[original[0]*ratio+pad_x,original[1]*ratio+pad_y,
                                  original[2]*ratio+pad_x,original[3]*ratio+pad_y]])
            restored=scale_boxes((1024,1024),padded,(height,width))[0].tolist()
            for got,want in zip(restored,original):self.assertAlmostEqual(got,want,places=4)
            box=gate.y.candidate_box(0,[restored[0]/width,restored[1]/height,restored[2]/width,restored[3]/height],.9)
            for got,want in zip(box.xywh,(.3,.3,.4,.4)):self.assertAlmostEqual(got,want,places=5)

    def fixture(self,root):
        one={'run':'smoke','initial_weights_sha256':'a'*64,'completed_epochs':1,'optimizer_updates':1,'updates':1,'elapsed_seconds':10}
        two={**one,'completed_epochs':2,'optimizer_updates':2,'updates':2,'elapsed_seconds':20,'checkpoint_sha256':'checkpoint'}
        for stage,code in [('smoke-phase-1',75),('smoke-phase-2',75),('checkpoint-phase-1',0),('checkpoint-phase-2',0),('smoke-export',0)]:
            (root/stage).mkdir();(root/stage/'exit_code.txt').write_text(str(code))
        for stage,record in [('checkpoint-phase-1',one),('checkpoint-phase-2',two)]:
            (root/stage/'stdout.log').write_text('R8_YOLO26_CHECKPOINT '+json.dumps(record)+'\n')
        export=root/'candidate-preview';export.mkdir()
        rows={f's{i}':[Box(0,(.5,.5,.2,.2),.9)] for i in range(24)}
        save_candidates(export/'candidates.json.gz',rows);write_archive(rows,export/'results.zip')
        report={'protocol':'r8-yolo26-o2m-candidates-v1','preview':True,'images':24,'image_stems':list(rows),
                'checkpoint_sha256':'checkpoint','head':'one2many','mapping_audit':{'passed':True,'box_count':24},
                'candidate_sha256':digest(export/'candidates.json.gz'),'archive_sha256':digest(export/'results.zip')}
        (export/'report.json').write_text(json.dumps(report))
        return two

    def test_advancing_two_epoch_smoke_is_admitted(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);two=self.fixture(root)
            with patch.object(gate.y,'inspect_checkpoint',return_value=two),patch.object(gate,'fingerprint',return_value='source'):
                record=gate.verify_smoke(root,'a'*64)
            self.assertEqual(record['source_sha256'],'source')
            self.assertEqual(record['resumed']['completed_epochs'],2)

    def test_missing_success_or_bad_mapping_is_rejected(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);two=self.fixture(root)
            (root/'smoke-phase-2/exit_code.txt').write_text('0')
            with self.assertRaisesRegex(ValueError,'Unsuccessful'):gate.verify_smoke(root,'a'*64)
            (root/'smoke-phase-2/exit_code.txt').write_text('75')
            p=root/'candidate-preview/report.json';r=json.loads(p.read_bytes());r['mapping_audit']['passed']=False;p.write_text(json.dumps(r))
            with patch.object(gate.y,'inspect_checkpoint',return_value=two),self.assertRaisesRegex(ValueError,'coordinate'):
                gate.verify_smoke(root,'a'*64)

    def test_changed_checkpoint_rejects_old_smoke(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);two=self.fixture(root)
            with patch.object(gate.y,'inspect_checkpoint',return_value={**two,'checkpoint_sha256':'other'}),self.assertRaisesRegex(ValueError,'changed'):
                gate.verify_smoke(root,'a'*64)

if __name__=='__main__':unittest.main()
