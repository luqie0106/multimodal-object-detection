import unittest
import torch
from e05_competition_eval import Box
from r12_rf_parity_evidence import input_record, compare_sets, match_counts, compare_evaluators, post_evidence


class EvidenceTests(unittest.TestCase):
    def test_query_permutation_does_not_change_set_matching(self):
        a=Box(0,(.3,.3,.1,.1),.8);b=Box(1,(.7,.7,.2,.2),.9)
        left={'image':[a,b]};right={'image':[b,a]}
        self.assertEqual(compare_sets(left,right)['0.95']['matched'],2)
        self.assertEqual(match_counts(left,{'image':[a,a,b]})['0.95']['matched'],2)

    def test_input_preserves_half_bool_and_padding(self):
        from types import SimpleNamespace
        x=SimpleNamespace(tensors=torch.ones(1,3,2,4,dtype=torch.float16),mask=torch.tensor([[[False]*4,[True]*4]]),no_padding=False)
        record=input_record(x)
        self.assertEqual(record['tensor'].dtype,torch.float16)
        self.assertEqual(record['mask'].dtype,torch.bool)
        self.assertFalse(record['no_padding'])

    def test_native_backend_missing_classes_matches_reference(self):
        preds=[{'boxes':torch.tensor([[0.,0.,10.,10.],[0.,0.,10.,10.]]),'scores':torch.tensor([.9,.8]),'labels':torch.tensor([2,12])}]
        targets=[{'boxes':torch.tensor([[0.,0.,10.,10.]]),'labels':torch.tensor([2]),'iscrowd':torch.tensor([0])}]
        result=compare_evaluators(preds,targets,'vernier',100)
        self.assertTrue(result['passed'])
        self.assertAlmostEqual(result['native']['map'],1.)
        self.assertEqual(result['contract']['gt_present_classes'],[2])

    def test_official_clip_and_filter_are_distinct(self):
        from rfdetr.models.postprocess import PostProcess
        raw={'pred_logits':torch.full((1,3,13),-20.),'pred_boxes':torch.tensor([[[-.2,.5,.1,.2],[.9,.5,.4,.2],[.5,.5,.2,.2]]])}
        raw['pred_logits'][0,0,0]=8.;raw['pred_logits'][0,1,1]=7.;raw['pred_logits'][0,2,12]=6.
        size=torch.tensor([[100,200]])
        post=PostProcess(3)(raw,size)[0]
        result=post_evidence(raw,post,size,3)['summary']
        self.assertEqual(result['official_clip_changed_rows_fp32'],2)
        self.assertEqual(result['custom_clip_changed_rows'],0)
        self.assertEqual(result['filter_order'],{'post_rows':3,'reserved_removed_first':1,'zero_area_foreground_removed_next':1,'retained':1})
        self.assertEqual(result['fp32_cpu_replay']['max_abs_pixel_difference_in_order'],0.)


if __name__=='__main__':unittest.main()
