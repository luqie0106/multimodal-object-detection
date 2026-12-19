"""M same proposal-lane CPU-testable training and inference steps.

A formal data/compute launcher does not exist until B provides a reviewed
held-out U result and the owner approves the matched branch run.
"""
from pathlib import Path
import json
import re
import torch

from bridge import require,digest,roi_features,exported_rows
from heads import sample_native,decode_logits
from modal import same_crop,paired_branches,loss_same_samples
from m_certificate import BCertificate,require_m_authority,load as load_exact

CROP_BATCH=96
TERM_STEPS=1400

def validate_pair_id(row,record,metadata_sha):
    """Dimensions alone are never proof of per-sample pixel alignment."""
    require(record['scope']=='IR_RGB_NATIVE_PIXEL_REGISTRATION_CERTIFICATE' and
        record['rgb_to_ir_2x3']==[[1,0,0],[0,1,0]] and record['calibration_evidence_id']
        and record['metadata_sha256']==metadata_sha and record['stem']==Path(row['file_name']).stem
        and record['width']==row['width'] and record['height']==row['height']
        and all(re.fullmatch('[a-f0-9]{64}',record[k]) for k in ('rgb_file_sha256','ir_file_sha256')),
        'missing authoritative alignment; never substitute IR or silently drop images')

class RegisteredPairs:
    def __init__(self,path,expected_sha,independent_audit,audit_sha,rgb_root,ir_root):
        require(digest(path)==expected_sha,'approved immutable registration manifest')
        d=json.loads(Path(path).read_bytes())
        require(d['scope']=='VERIFIED_PER_IMAGE_RGB_IR_REGISTRATION_WITH_ORIGINAL_SHA256','one reviewed paired registration provenance')
        self.rows=d['by_stem'];self.sha=expected_sha;self.audit_sha=audit_sha
        proof=load_exact(independent_audit,audit_sha)
        require(proof['scope']=='INDEPENDENT_VERIFIED_NATIVE_PIXEL_REGISTRATION' and
            proof['approved_manifest_sha256']==self.sha and proof['calibration_source'] and
            proof['authority_document_sha256']==d['authority_document_sha256'] and
            re.fullmatch('[a-f0-9]{64}',proof['authority_document_sha256']) is not None and
            set(proof['verified_by_stem'])==set(self.rows),'reviewed real calibration proof bound to each paired frame')
        self.proof_sha=proof['authority_document_sha256']
        for s,r in self.rows.items():
            v=proof['verified_by_stem'][s]
            require(v['calibration_evidence_id']==r['calibration_evidence_id'] and
                v['rgb_to_ir_2x3']==r['rgb_to_ir_2x3'] and v['rgb_file_sha256']==r['rgb_file_sha256']
                and v['ir_file_sha256']==r['ir_file_sha256'] and
                [v['width'],v['height']]==[r['width'],r['height']],
                'different authority calibration/byte IDs; neither asserted bool nor equal dimensions suffices')
        self.roots=(Path(rgb_root).resolve(strict=True),Path(ir_root).resolve(strict=True))

    def load(self,row):
        import cv2
        stem=Path(row['file_name']).stem
        q=self.rows.get(stem)
        require(q is not None,'missing true IR support; stop, never omit a paired sample')
        validate_pair_id(row,q,self.proof_sha)
        image=[]
        for root,route,key in zip(self.roots,('rgb_path','ir_path'),('rgb_file_sha256','ir_file_sha256')):
            f=(root/q[route]).resolve(strict=True)
            require(f.is_relative_to(root) and digest(f)==q[key],'registered input bytes or path scope differ')
            v=cv2.imread(str(f),cv2.IMREAD_COLOR if route=='rgb_path' else cv2.IMREAD_UNCHANGED)
            require(v is not None,'no registered image fallback')
            image.append(torch.from_numpy(v.copy()))
        return packed_pair(image[0].permute(2,0,1),image[1],q,row,self.proof_sha)

def grayscale_rgb(bgr):
    require(bgr.ndim==3 and bgr.shape[0]==3,'exact raw three-channel BGR observation')
    return (bgr.float()*torch.tensor([.114,.587,.299],device=bgr.device)[:,None,None]).sum(0)

def packed_pair(raw_bgr,raw_ir,alignment_row,row,metadata_sha):
    validate_pair_id(row,alignment_row,metadata_sha)
    require(raw_ir.ndim==2 and raw_ir.shape==raw_bgr.shape[1:]==(row['height'],row['width']),
            'same registered support; no fallback')
    return torch.stack((grayscale_rgb(raw_bgr),raw_ir.float()))[:,None]

def crop_batches(raw,boxes,meta):
    if not len(boxes):return same_crop(raw,boxes,meta)
    return torch.cat([same_crop(raw,boxes[i:i+CROP_BATCH],meta) for i in range(0,len(boxes),CROP_BATCH)],dim=1)

def _frozen_head(roi,head,packet,boxes):
    r,x=roi_features(roi,packet,boxes)
    with torch.no_grad(),torch.autocast(x.device.type,enabled=False):
        c,b=head(x)
    return r,c.float().detach(),b.float().detach()

class MatchedM:
    def __init__(self,roi,frozen_u,certificate: BCertificate,registered: RegisteredPairs,
                 approval_path,approval_sha,seed,device):
        require_m_authority(approval_path,approval_sha,certificate,registered)
        certificate.authenticate_head(frozen_u)
        self.registered=registered
        require(not frozen_u.training and not any(p.requires_grad for p in frozen_u.parameters()),'M cannot train original U/RGB regression')
        self.roi=roi;self.u=frozen_u;self.seed=seed
        self.models=paired_branches(seed,device)
        self.opt={k:torch.optim.AdamW(q.parameters(),lr=1e-4,weight_decay=.01)
                 for k,q in self.models.items()}
    def update(self,t,micros):
        require(0<=t<TERM_STEPS and len(micros)==2,'same batch1 cumulative2, both 2×700')
        f=.10+.9*min(t,99)/99
        for q in self.opt.values():
            for g in q.param_groups:g['lr']=1e-4*f
            q.zero_grad(set_to_none=True)
        audit=[]
        for k,(packet,pair,gt,lab) in enumerate(micros):
            # U menu made once, unchanged. Native training-only assignment is
            # shared literally once across modalities.
            q=sample_native(self.roi,packet,packet.menus[1],gt,lab,self.seed*1000003+t*2+k)
            require(len(q.pos_is_gt)==len(q.pos_bboxes),'native positives identity')
            fg=(q.pos_is_gt==0)
            xy=torch.cat((q.pos_bboxes[fg],q.neg_bboxes))
            y=torch.cat((q.pos_gt_labels[fg],torch.full((len(q.neg_bboxes),),12,device=gt.device,dtype=torch.long)))
            require(len(y)>0,'no actual sampled proposal, no simulated modal update')
            # Do not present inserted GT boxes to either auxiliary branch.
            r,c,b=_frozen_head(self.roi,self.u,packet,xy)
            patch=crop_batches(pair.to(device=xy.device),xy,packet.meta)
            out=loss_same_samples(self.models,patch,c,y)
            for v in out.values():
                require(bool(torch.isfinite(v)),'finite matched modality loss')
                (v/2).backward()
            audit.append(dict(real_positive=int(fg.sum()),real_background=len(q.neg_bboxes),
                        GT_only_excluded=int(q.pos_is_gt.sum()),loss={k:float(v.detach()) for k,v in out.items()}))
        for k,q in self.models.items():
            torch.nn.utils.clip_grad_norm_(q.parameters(),.1,error_if_nonfinite=True);self.opt[k].step()
        return audit

@torch.no_grad()
def read_modal_logits(matched,packet,pair,isp):
    """No extra feature extraction call; cached permuted patches are explicit input."""
    xy=packet.menus[1].boxes
    r,c,b=_frozen_head(matched.roi,matched.u,packet,xy)
    patch=crop_batches(pair.to(device=xy.device),xy,packet.meta)
    require(isp.shape==patch[1].shape and isp.dtype==patch[1].dtype and
        isp.device==patch[1].device,'one independently sealed same-shape IR perturbation')
    z={'U':c,'RGB-luma':matched.models['RGB'](patch[0],c)[1],
       'IR':matched.models['IR'](patch[1],c)[1],
       'IR_permuted':matched.models['IR'](isp,c)[1]}
    return {name:decode_logits(matched.roi,matched.u,packet,r,v,b) for name,v in z.items()}
