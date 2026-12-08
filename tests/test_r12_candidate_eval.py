import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from e05_competition_eval import Box, CLASSES
import r12_candidate_eval as r12
from r4b_collect_candidates import digest


class CandidateTests(unittest.TestCase):
    def test_rf_uses_frozen_weight_and_reports_high_iou_and_small_hits(self):
        base=r12.base
        gt={'a':[Box(0,(.5,.5,.02,.02))]}
        bank={'a':[Box(0,(.5,.5,.02,.02),.8)]}
        members={'r0_1024':bank,'other':bank}
        def fuse(models,weights,threshold):return models[0]
        result=base.evaluate_rows(bank,gt,['r0_1024','other'],[1,10],members,bank,
                                 candidate_family='rf',fuse_fn=fuse,submit_fn=lambda x:x)
        self.assertEqual(result['weights']['enhanced_candidate'],1)
        self.assertGreater(result['metrics']['candidate-single']['AP95'],.08)
        self.assertEqual(result['unique_gt_hits_vs_F1+RT4']['candidate']['0.90']['by_normalized_gt_area']['small']['source_hits'],1)

    def test_joint_reuses_cache_keeps_total_weight15_and_detects_unique_hit(self):
        base=r12.base
        with TemporaryDirectory() as tmp:
            root=Path(tmp); rt=root/'rt.json.gz'; rt.write_bytes(gzip.compress(json.dumps({'a':[]}).encode()))
            d={'a':[]};r={'a':[Box(0,(.5,.5,.02,.02),.8)]};truth=[Box(0,(.5,.5,.02,.02))]
            def validate(folder,stems,family):return folder,None,{'family':family}
            def rows(path,stems):return d if path in (root/'deim',rt) else r
            seen=[]
            def fuse(models,weights,threshold):
                seen.append(list(weights));return [b for bank in models for b in bank]
            score=lambda truth,pred:{'mAP50-95':0.5}
            with patch.object(base,'f1_holdout',return_value=(['a'],['r0_1024'],[11],{'r0_1024':d})),patch.object(base,'_validate_candidate_dir',side_effect=validate),patch.object(base,'_read_rows',side_effect=rows),patch.object(base,'RT_CACHE',rt),patch.object(base,'RT_SHA256',digest(rt)),patch.object(r12,'read_labels',return_value=(truth,[])),patch.object(base,'_fusion_backend',return_value=(fuse,lambda x:x)),patch.object(base,'_score_summary',side_effect=score),patch.object(base,'F1_MAP_EXPECTED',.5),patch.object(base,'ENHANCED_MAP_EXPECTED',.5):
                result=r12.joint(root/'deim',root/'rf',root/'out')
            self.assertEqual(sum(seen[-1]),15)
            self.assertEqual(result['RF_unique_hits_vs_DEIM']['0.90']['total']['unique_hits'],1)
            self.assertEqual(result['RF_unique_hits_vs_DEIM']['0.90']['total']['common_misses'],0)
            self.assertTrue((root/'out/comparison.json').is_file())


if __name__=='__main__':unittest.main()
