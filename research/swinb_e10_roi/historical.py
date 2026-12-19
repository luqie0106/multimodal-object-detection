"""Derive no new association: original B raw row identity is the Q32 pool authority."""
import gzip
import json
from pathlib import Path
import re
import numpy as np
from bridge import E10_SHA,H600_SHA,digest,require,ensure_meta

HEX=re.compile('[0-9a-f]{64}')
HIST_SCOPE='B_E10_HISTORICAL_Q32_EXACT_AUTHORITY'
FIELDS=['class','cx','cy','w','h','score','query']
REFS={'P2E2':'00620e3393f70c831f4da9a5cfb6d985064169287f50e266e2e91039ce3642da',
      'P13E2':'184df40450a8373bf120ea6b5a2d708c44988cf165629dfb24ae1e2ea6b7b9de'}

def pinned(f,h):
    p=Path(f)
    require(isinstance(h,str) and HEX.fullmatch(h) is not None and digest(p)==h,'historical identity changed: '+str(p))
    return p

def np64_native(det,labels,meta):
    """Identical score_gpu.py::normalize using FP64 in the actual resized frame."""
    h,w,*_=ensure_meta(meta)
    require(not meta['flip'],'historical normalization only for native evaluation')
    z=det.detach().double().cpu().numpy()
    c=labels.detach().cpu().numpy().astype('d')
    x,y,u,v,p=z.T
    return np.column_stack((c,(x+u)/(2*w),(y+v)/(2*h),(u-x)/w,(v-y)/h,p))

def det_order(pair):
    b,k=pair
    return np.column_stack((k.detach().float().cpu().numpy(),b.detach().float().cpu().numpy()))

def raw_coords(x,h,w):
    """The immutable historical numpy float32 coordinate transform (not Torch reassociate)."""
    x=np.asarray(x,dtype=np.float32)
    scale=np.asarray([w,h],dtype=np.float32)
    a=np.clip((x[:,:2]-x[:,2:]/2)*scale,0,scale)
    b=np.clip((x[:,:2]+x[:,2:]/2)*scale,0,scale)
    return np.concatenate(((a+b)/(2*scale),(b-a)/scale),axis=1)

def fingerprint(candidate):
    b,q,c=candidate
    return np.column_stack((c.detach().cpu().numpy().astype('d'),
                            b.detach().float().cpu().numpy().astype('d'),
                            q.detach().cpu().numpy().astype('d')))

class Ref:
    def __init__(self,old,hist,authority,expected_sha,stems,*,prefix_only=False):
        self.authority=expected_sha
        self.h=json.loads(pinned(authority,expected_sha).read_bytes())
        require(self.h['scope']==HIST_SCOPE and self.h['parent']==E10_SHA and
            self.h['h600_images_sha256']==H600_SHA and self.h['ap_npz']==REFS and
            len(stems)==len(set(stems))==600 and set(self.h['q_q32_rpn_roi_frame_sha256'])==set(stems[:32] if prefix_only else stems),
            'reviewed existing Q/Q32/RPN->RoI plus two scored references')
        self.hist=hist; asset=self.h['raw300_sha256']
        if prefix_only:
            evidence=json.loads(pinned(hist/'gpu_end.json',self.h['original_multihead_receipt_sha256']).read_bytes())
            require(evidence['images']==600 and evidence['updates']==0 and evidence['ops']['fused_forward']==7200 and
                    pinned(hist/'gpu.exit',self.h['original_gpu_exit_sha256']).read_text().strip()=='0',
                    'trusted prior native GPU H600 historical archive')
        pub=json.loads(pinned(old/'export/raw300-release.json',self.h['raw300_release_sha256']).read_bytes())
        require(pub['outcome']=='RAW300_SEALED' and pub['sha256']==asset and pub['same_forward'] is True
                and (pub['images'],pub['per_image'])==(600,300),'not original B E10 same-forward raw300')
        src=json.loads(pinned(old/'export/fusion-raw300.json',asset).read_bytes())
        require(src['endpoint']==E10_SHA and src['coordinate_system']=='original-normalized-cxcywh' and
                src['row_format']==FIELDS,'original query×class raw300 format')
        self.native=src['rows']
        with gzip.open(pinned(hist/'full/Q32raw.json.gz',self.h['q32raw_sha256']),'rt') as f:
            self.q32=json.load(f)
        require(set(self.native)==set(self.q32)==set(stems),'old Q32 requires complete stem universe')
        for pool,h in REFS.items():
            with np.load(pinned(hist/'pool'/(pool+'-precision.npz'),h),allow_pickle=False) as a:
                require(len(a['stems'])==len(stems) and set(a['stems'].tolist())==set(stems),
                        'exact mature matched historical AP ledger scope')
        for stem in stems:
            o=np.asarray(self.native[stem],dtype='d');q=np.asarray(self.q32[stem],dtype='d')
            require(q.shape==o.shape==(300,7) and np.isfinite(o).all() and np.isfinite(q).all() and
                np.array_equal(q[:,[0,5,6]],o[:,[0,5,6]]) and
                len({(c,j) for c,j in q[:,[0,6]]})==300 and
                ((q[:,0]>=0)&(q[:,0]<12)&(q[:,6]>=0)&(q[:,6]<300)).all() and
                np.array_equal(q[:,[0,6]],q[:,[0,6]].astype(np.int64)) and
                np.all(np.diff(q[:,5])<=0) and ((q[:,5]>0)&(q[:,5]<=1)).all(),
                'historical Q32 identity/order/class/score cannot be changed or rank-joined '+stem)

    def check(self,roi,packet,stem):
        from bridge import original_roi_readout
        h,w,oh,ow=ensure_meta(packet.meta)
        p=pinned(self.hist/'gpu'/(stem+'.npz'),self.h['q_q32_rpn_roi_frame_sha256'][stem])
        with np.load(p,allow_pickle=False) as old:
            require(np.array_equal(np.asarray([h,w]),old['hw']) and
                    np.array_equal(np.asarray([oh,ow]),old['ori']) and
                    np.array_equal(det_order(packet.native_query),old['Q']) and
                    np.array_equal(det_order(packet.native_q32),old['Q32']) and
                    np.array_equal(det_order(original_roi_readout(roi,packet)),old['ROI']) and
                    np.array_equal(packet.native_rpn.detach().float().cpu().numpy(),old['rpn']),
                    'same native Q/Q32/RPN->RoI/resized coordinates before mutable work '+stem)
        self.raw_check(packet,stem)

    def raw_check(self,packet,stem):
        require(np.array_equal(fingerprint(packet.raw_parent),np.asarray(self.native[stem],dtype='d')),
                'new native raw300 query/class/score/order/geometry differs from original same-forward ingress '+stem)
        q=np.asarray(self.q32[stem],dtype='d'); h,w,*_=ensure_meta(packet.meta)
        validate_q32(q,packet.query_pool,packet.raw_q32,h,w,stem)
        # Never substitute a freshly-sorted float tensor as the historical score bank.
        return q

def validate_q32(q,pool,q32,h,w,stem):
    state=fingerprint(pool)
    ids=q[:,6].astype(np.int64)
    require(np.array_equal(state[:,[0,5,6]],q[:,[0,5,6]]) and
        np.array_equal(raw_coords(q32.detach().float().cpu().numpy()[ids],h,w),q[:,1:5]),
        'Q32 not exact by immutable old query×class/score/geometry/order '+stem)

def pretrain_gate(stems,load,check,guard,receipt):
    """Run in actual GPU entry before an optimizer exists; no labels."""
    require(len(stems)==32 and len(set(stems))==32,'unchanged first 32 H600 image identities')
    for s in stems:
        guard()
        check(load(s),s)
    receipt({'outcome':'TRUE_HISTORICAL_PREFIX_NO_UPDATES','prefix':32,'updates_per_arm':0,'h600_labels_read':False})
