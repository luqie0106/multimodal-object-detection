"""Cold regressions with real Python/NumPy/Torch types; never opens project payloads."""
from argparse import Namespace
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch

import entry as E
from bridge import E10_SHA,digest
from historical import validate_q32,raw_coords,np64_native,pretrain_gate
from m_certificate import BCertificate,B_SCOPE,M_MENU
from conditional_m import RegisteredPairs
from visual_scores import groups
from visual_replay import fixed_packets,ARMS
from test_cpu import m

class ReadOnlyProofTests(unittest.TestCase):
    def test_real_entry_transition_stops_before_fit_or_export(self):
        with patch.object(E,'prove_prefix',side_effect=ValueError('exact old row mismatch')), \
             patch.object(E,'fit') as f,patch.object(E,'evaluation') as out:
            with self.assertRaisesRegex(ValueError,'exact old row'):
                E.run_checked(None,None,None,{'R':'r','U':'u'},None,None)
            f.assert_not_called();out.assert_not_called()
        with patch.object(E,'prove_prefix',return_value=2) as v,patch.object(E,'fit',return_value='pair') as f, \
             patch.object(E,'evaluation') as t:
            E.run_checked('out','ft','m',{'R':'r','U':'u'},'budget','histry')
            v.assert_called_once_with('out','ft','m','budget','histry')
            f.assert_called_once_with('out','ft','m',{'R':'r','U':'u'},'budget',2)
            t.assert_called_once_with('out','ft','m','budget','histry','pair')
        a={};names=list(range(32))
        pretrain_gate(names,int,lambda pkt,s:self.assertEqual(pkt,s),lambda:None,a.update)
        self.assertEqual(a['updates_per_arm'],0)

    def test_raw300_can_not_change_subtle_row_identity_or_geometry(self):
        q=torch.tensor([[.28,.76,.13,.09],[.78,.17,.12,.23]],dtype=torch.float32)
        c=torch.tensor([5,2]);i=torch.tensor([1,0]);cx=raw_coords(q[i].numpy(),73,117)
        v=torch.tensor(np.column_stack((cx,[.625,.25])),dtype=torch.float32)
        sealed=np.column_stack((c.numpy(),v.numpy(),i.numpy())).astype('d')
        validate_q32(sealed,(v,i,c),q,73,117,'fixture')
        for column in (0,1,5,6):
            invalid=sealed.copy()
            invalid[0,column]=np.nextafter(invalid[0,column],np.inf)
            if column==6:invalid[0,column]=0.
            with self.assertRaisesRegex(ValueError,'exact'):
                validate_q32(invalid,(v,i,c),q,73,117,'fixture')
        with self.assertRaises(ValueError):
            validate_q32(sealed,(v.flip(0),i.flip(0),c.flip(0)),q,73,117,'ordered')
        det=torch.tensor([[9.6,6.4,16.,12.8,.625]])
        z=np64_native(det,torch.tensor([3]),m())
        x,y,u,v,s=det.numpy().astype('d')[0]
        np.testing.assert_array_equal(z,[[3,(x+u)/256,(y+v)/128,(u-x)/128,(v-y)/64,s]])

    def test_visual_equal_support_and_stable_frozen_seats(self):
        rows={s:[[1,.35,.35,.20,.20,.7],[1,.4,.4,.2,.2,.5]] for s in 'abc'}
        b=[dict(row=rows[s][i],scene=s,stem=s,position=i,
            metrics=dict(cls_margin_bg=v,cls_margin_other=v,D=.1 if i==0 else 0,
                        U=.2 if i==0 else 0,stability_known=i==0))
            for s,v in zip('abc',[1.,-.5,.2]) for i in range(2)]
        y=groups(b)
        self.assertTrue(all(b[i]['metrics']['stability_known']==b[j]['metrics']['stability_known'] for i,j in enumerate(y)))
        out,diag=fixed_packets(rows,list(rows),{s:(s,0) for s in rows},b)
        self.assertEqual(tuple(out),ARMS)
        self.assertEqual(out['REF'],rows)
        self.assertEqual(diag['cross_scene'],6)
        for k,by in out.items():
            for s in rows:self.assertEqual([r[:5] for r in by[s]],[r[:5] for r in rows[s]])

    def test_heldout_certificate_requires_both_seals_and_real_u_tensor_contents(self):
        def put(d,fn,obj):
            p=d/fn;p.write_text(json.dumps(obj));return p,digest(p)
        with tempfile.TemporaryDirectory() as d:
            z=Path(d);bank=z/'b';score=z/'score';bank.mkdir();score.mkdir()
            fake=z/'bool.json';fake.write_text('{"held_out_success":true,"mixed_candidates_exact":true}')
            with self.assertRaises((KeyError,ValueError)):
                BCertificate(fake,digest(fake),bank,score)
            h=torch.nn.Linear(2,2).eval();h.requires_grad_(False);p=bank/'U-final-raw.pth'
            torch.save(h.state_dict(),p);uh=digest(p)
            _,f=put(bank,'fit-seal.json',dict(outcome='FROZEN_E10_TWO_NATIVE_ROI_CLONES_COMPLETE',updates_per_arm=1400,
                 independent_u=dict(name=p.name,arm='U',updates=1400,parent_sha256=E10_SHA,sha256=uh,bytes=p.stat().st_size)))
            _,s=put(bank,'sealed-h600.json',dict(scope='B_HYBRID',endpoint=E10_SHA,images=600,fit_seal_sha256=f,
                 h600_labels_read=False,test1000=False,sha256_by_stem={str(j):'test-frames' for j in range(600)}))
            gp,g=put(z,'fake-gpu.json',dict(outcome='COMPLETE',native_status=0,safe_release=True,gpu_bank_sha256=s,
                 service=dict(MainPID='0',ControlPID='0',ActiveState='inactive')))
            report=dict(stage='S0',scope='same_B_x2_only',menu=M_MENU,held_out_images=600,parent_sha256=E10_SHA,
                   fit_sha256=f,bank_sha256=s,gpu_terminal_sha256=g,gt_read_after_candidates_sealed=True,test1000=False,
                   U_sha256=uh,pool_report={k:dict(paired_independent_geometry=dict(new=[2]*10)) for k in ('P2E2','P13E2')},
                   independent_native={k:{} for k in ('Q32','R_RPN','R_Mix','U_Mix')})
            _,sc=put(score,'complete.json',report)
            cert,ch=put(z,'cert.json',dict(scope=B_SCOPE,parent_sha256=E10_SHA,menu=M_MENU,
                fit_sha256=f,bank_sha256=s,u_sha256=uh,native_gpu_terminal=str(gp),gpu_terminal_sha256=g,score_sha256=sc,
                decision=dict(why='actually_new_mixed_proposals',pool='P2E2',comparison='paired_independent_geometry',
                    threshold_slot=8,witness_positive_count=2)))
            c=BCertificate(cert,ch,bank,score);c.authenticate_head(h)
            h.bias.data.add_(1)
            with self.assertRaisesRegex(ValueError,'authenticated frozen'):c.authenticate_head(h)
            report['pool_report'].pop('P13E2');put(score,'complete.json',report)
            with self.assertRaisesRegex(ValueError,'identity changed'):BCertificate(cert,ch,bank,score)

    def test_equal_dims_do_not_substitute_registration_authority(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);q=p/'assets.json';q.write_text(json.dumps(dict(scope='VERIFIED_PER_IMAGE_RGB_IR_REGISTRATION_WITH_ORIGINAL_SHA256',
                 authority_document_sha256='1'*64,by_stem={'x':dict(width=640,height=360,verified_exact_pixel_affine=True)})))
            r=p/'audit.json';r.write_text(json.dumps(dict(scope='INDEPENDENT_VERIFIED_NATIVE_PIXEL_REGISTRATION',
                 approved_manifest_sha256=digest(q),calibration_source='fixture',authority_document_sha256='1'*64,verified_by_stem={})))
            with self.assertRaisesRegex(ValueError,'each paired frame'):
                RegisteredPairs(q,digest(q),r,digest(r),p,p)

if __name__=='__main__':unittest.main()
