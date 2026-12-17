"""Hybrid-QF Stage B: supervised external queries over frozen native ECDet memory.

No scheduling entry point; smoke runs exactly one update on official development data.
The auxiliary branch may be admitted later. It never replaces the untouched baseline.
"""
import argparse
import collections
import json
import os
from pathlib import Path
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import batched_nms, box_convert, generalized_box_iou, sigmoid_focal_loss

ROOT = Path.cwd().resolve()
RR = ROOT / 'runs/research'
QF = RR / 'qf-detr-20261217a/src'
NRF = RR / 'nrf-20261217a'
B700 = RR / 'c3r-20261214a/B.json'
B700_SHA = '3a5e334c61ebf374c2dd00e3213503171b71564f71c5ac66ea538074ce12a34a'
QF_SHA = '5eb2f7f461c777af6d6e2eb6a9fa00f42fac5dd6e8f9cd3903d1864259cecac4'
CLASSES = 12
CAP = 64


class DevRows:
    """Use the three frozen NRF B extracts, not H600 or production banks."""
    def __init__(self, qf):
        if qf.sha(B700) != B700_SHA:
            raise ValueError('not the official C-3R B700 development partition')
        doc = qf.read(B700)
        if [c['id'] for c in doc['categories']] != list(range(CLASSES)):
            raise ValueError('unexpected training class map')
        files = {Path(r['file_name']).stem: r for r in doc['images']}
        self.sources = [torch.load(NRF / f'features-{k}B.pt', map_location='cpu',
                                   mmap=True, weights_only=True) for k in 'ERD']
        keys = set(self.sources[0])
        if len(keys) != 243 or not keys <= files.keys() or any(s.keys() != keys for s in self.sources):
            raise ValueError('B extracts disagree or contain non-B700 identities')
        self.frames = {k: files[k] for k in sorted(keys)}
        self.gt = collections.defaultdict(list)
        ids = {f['id'] for f in self.frames.values()}
        for a in doc['annotations']:
            if a['image_id'] in ids:
                self.gt[a['image_id']].append(a)

    def truth(self, k, device):
        f = self.frames[k]
        out, labels = [], []
        for a in self.gt[f['id']]:
            x,y,w,h = a['bbox']
            wh = (f['width'], f['height'])
            corners = [max(0., min(1., v)) for v in (x/wh[0], y/wh[1], (x+w)/wh[0], (y+h)/wh[1])]
            if a.get('iscrowd', 0) or corners[2]<=corners[0] or corners[3]<=corners[1]:
                continue
            out.append(corners)
            labels.append(a['category_id'])
        return {'boxes':box_convert(torch.tensor(out, device=device, dtype=torch.float32).reshape(-1,4),
                                    'xyxy','cxcywh'),
                'labels':torch.tensor(labels, device=device, dtype=torch.long)}

    def proposals(self, k, device):
        from ensemble_boxes import weighted_boxes_fusion
        streams, lineage = [], []
        for family, source in zip('ERD', self.sources):
            rows = source[k]['rows']
            cats = rows[:,0].long()
            xyxy = box_convert(rows[:,1:5], 'cxcywh', 'xyxy').clamp(0.,1.)
            valid = (rows[:,5] >= .001) & (xyxy[:,2:] > xyxy[:,:2]).all(1)
            ids = valid.nonzero().flatten()
            ix = ids[batched_nms(xyxy[valid].float(), rows[valid,5].float(), cats[valid], .70)[:100]]
            streams.append((xyxy[ix], rows[ix,5], cats[ix]))
            lineage.append([(family, i, int(source[k]['query_id'][i])) for i in ix.tolist()])
        box, score, cls = weighted_boxes_fusion(*[[a[i].numpy() for a in streams] for i in range(3)],
                                                weights=[2.,4.,4.], iou_thr=.75, skip_box_thr=.001)
        rc, rs, rl, rid = [], [], [], []
        seen = set()
        for i in range(max(map(len,lineage), default=0)):
            for stream, identifiers in zip(streams,lineage):
                b,s,c = stream
                if i >= len(identifiers):
                    continue
                key = (int(c[i]), *(round(float(v),6) for v in b[i]))
                if key in seen:
                    continue
                seen.add(key)
                rc.append(b[i].tolist()); rs.append(float(s[i])); rl.append(int(c[i])); rid.append(identifiers[i])
                if len(rid) == CAP:
                    break
            if len(rid) == CAP:
                break
        n = min(len(box), CAP)
        out = dict(boxes=box_convert(torch.tensor(box[:n].tolist()+rc, dtype=torch.float32,
                                device=device).reshape(-1,4),'xyxy','cxcywh'),
                   classes=torch.tensor(cls[:n].tolist()+rl, dtype=torch.long, device=device),
                   scores=torch.tensor(score[:n].tolist()+rs, dtype=torch.float32, device=device),
                   kinds=torch.tensor([0]*n+[1]*len(rc), dtype=torch.long, device=device),
                   ids=[('WBF', i, -1) for i in range(n)] + rid)
        # Separate from selected external queries: retain all D/E/R unaveraged NMS survivors.
        raw = [(family, stream, ids) for family,stream,ids in zip('ERD',streams,lineage)]
        return out, raw


def valid_corners(d, shapes, device):
    ret=[]; j=0
    for h,w in shapes:
        rc = d.valid_mask[0,j:j+h*w,0].reshape(h,w).nonzero()
        lo, hi = rc.amin(dim=0).flip(0), rc.amax(dim=0).flip(0)
        if int(rc.shape[0]) != int(((hi-lo+1).prod()).item()):
            raise ValueError('valid feature mask is not the native rectangle')
        denom=torch.tensor([w,h],dtype=torch.float32,device=device)
        ret.append(((lo+.5)/denom,(hi+.5)/denom)); j+=h*w
    return ret


class VisualAdapter(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.adapt = nn.Sequential(nn.LayerNorm(dim+4+2+CLASSES+1),
                                   nn.Linear(dim+4+2+CLASSES+1,64), nn.GELU(), nn.Linear(64,dim))
        self.box = nn.Linear(dim,4)
        self.cls = nn.Linear(dim,CLASSES)
        # Identity baseline is the explicit off-switch, not randomized admission.
        # Small (not zero) heads also backpropagate to the adapter on update 1.
        for head in (self.box,self.cls):
            nn.init.normal_(head.weight,std=1e-3)
            nn.init.zeros_(head.bias)

    def refine(self, qf, outer, cap, p, sample_visual=True):
        args, kw = cap
        spatial, _, _, mem, shapes = args[:5]
        d = outer.decoder
        if spatial is not None or kw['dn_meta'] is not None or kw['attn_mask'] is not None or d.training:
            raise ValueError('expected unchanged native ECDet evaluation memory contract')
        ref = p['boxes'].float()
        if len(ref) == 0:
            return dict(pred_boxes=ref[None], pred_logits=ref.new_empty((1,0,CLASSES)))
        cat = F.one_hot(p['classes'], CLASSES).float()
        kind = F.one_hot(p['kinds'],2).float()
        prior = torch.logit(p['scores'].float().clamp(.001,.999))
        with torch.no_grad():
            token = qf.sample_content(mem, shapes, outer.valid_mask, ref, valid_corners(outer,shapes,mem.device))
            value = d.value_op(mem,None,None,kw.get('memory_mask'),shapes)
            pos = outer.query_pos_head(ref[None]).clamp(-10,10)
            if not sample_visual:
                token = torch.zeros_like(token)
                value = tuple(torch.zeros_like(v) for v in value)
        evidence = torch.cat((token[0].float(),ref,kind,cat,prior[:,None]),dim=-1)
        query = token + self.adapt(evidence)[None]
        # Actual frozen native layer, not a reconstructed ROI proxy or a detached surrogate.
        z = d.layers[0](query, ref[None,:,None,:], value, shapes, None, pos)
        delta = self.box(z).float()
        pred = (torch.logit(ref.clamp(1e-6,1-1e-6))[None]+delta).sigmoid()
        legal = box_convert(box_convert(pred,'cxcywh','xyxy').clamp(0,1),'xyxy','cxcywh')
        prior_logits = cat * prior[:,None] + (1-cat) * (-4.59512)
        return dict(pred_boxes=legal,pred_logits=self.cls(z).float()+prior_logits[None])


def run_branches(qf, model, adapter, x, p, raw, *, enabled):
    if not enabled:
        with torch.no_grad():
            return model(x), raw, None
    args = []
    def capture(_m, a, kw):
        args.append((a,kw))
    h = model.decoder.decoder.register_forward_pre_hook(capture,with_kwargs=True)
    try:
        with torch.no_grad():
            native = model(x)
    finally:
        h.remove()
    if len(args)!=1:
        raise ValueError('unexpected native decoder capture count')
    return native, raw, adapter.refine(qf,model.decoder,args[0],p)


def losses(matcher, pred, truth):
    tgt = torch.zeros_like(pred['pred_logits'])
    if truth['labels'].numel():
        i,j = matcher(pred,[truth])['indices'][0]
        a,b = pred['pred_boxes'][0,i],truth['boxes'][j]
        tgt[0,i,truth['labels'][j]] = 1
        ld = F.l1_loss(a,b,reduction='sum')/max(1,len(i))
        lg = (1-generalized_box_iou(box_convert(a,'cxcywh','xyxy'),
                                    box_convert(b,'cxcywh','xyxy')).diagonal()).mean()
    else:
        i = []
        ld = lg = pred['pred_boxes'].sum()*0
    lf = sigmoid_focal_loss(pred['pred_logits'],tgt,alpha=.25,gamma=2.,reduction='sum')/max(1,len(i))
    return 5*ld+2*lg+lf, (ld,lg,lf), len(i)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('smoke','train'))
    p.add_argument('--steps',type=int,default=1)
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.steps<1 or (a.mode=='smoke' and (a.device!='cpu' or a.steps!=1)):
        p.error('smoke requires CPU and exactly one update')
    if a.device=='cpu' and os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        p.error('CUDA_VISIBLE_DEVICES must be empty for CPU mode')
    if a.device=='cuda':
        import fcntl
        lock = ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
        fd = int(os.environ['MMD_GPU_LOCK_FD'])
        if not os.path.samestat(os.fstat(fd),lock.stat()):
            p.error('incorrect shared GPU lock FD')
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    a.out.mkdir(parents=True,exist_ok=False)
    t,c=time.monotonic(),time.process_time()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(20261218)
    sys.path.insert(0,str(QF))
    sys.path.append(str(ROOT/'runs/ops/r45-production-20261207/prodenv/lib/python3.10/site-packages'))
    import qf
    if qf.sha(Path(qf.__file__)) != QF_SHA:
        raise ValueError('not the verified original QF source')
    rows=DevRows(qf)
    model,post,tf=qf.load(a.device)
    from engine.edgecrafter.matcher import HungarianMatcher
    matcher=HungarianMatcher(dict(cost_class=2,cost_bbox=5,cost_giou=2),use_focal_loss=True)
    adapter=VisualAdapter(model.decoder.hidden_dim).to(a.device)
    optimizer=torch.optim.AdamW(adapter.parameters(),lr=3e-4,weight_decay=1e-4)
    rng=torch.Generator().manual_seed(20261218)
    permutation=torch.randperm(len(rows.frames),generator=rng).tolist()
    keys=list(rows.frames)
    if a.mode=='smoke':
        # A known nonempty Dev frame, chosen using only its training annotations.
        key=next((k for k in keys if rows.truth(k,a.device)['labels'].numel()>0),None)
        if key is None: raise ValueError('smoke requires real GT')
    stats = []
    for i in range(a.steps):
        if a.mode!='smoke':
            if i and i%len(keys)==0:permutation=torch.randperm(len(keys),generator=rng).tolist()
            key=keys[permutation[i%len(keys)]]
        f=rows.frames[key]; ext,raw=rows.proposals(key,a.device)
        gt=rows.truth(key,a.device)
        x=qf.tensor(f,tf,a.device)
        if a.mode=='smoke':
            with torch.no_grad(): base=model(x)
            disabled,raw0,none=run_branches(qf,model,adapter,x,ext,raw,enabled=False)
            if none is not None or raw0 is not raw or any(
                not torch.equal(base[k],disabled[k]) for k in ('pred_boxes','pred_logits')):
                raise ValueError('baseline-disabled bypass drift')
            base_rows=qf.post_rows(base,post,f,torch)
            if base_rows!=qf.post_rows(disabled,post,f,torch):
                raise ValueError('native scored row bypass drift')
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=a.device,dtype=torch.bfloat16,enabled=a.device=='cuda'):
            native,raw1,pred=run_branches(qf,model,adapter,x,ext,raw,enabled=True)
        if not len(ext['ids']):
            raise ValueError('no external candidates for train frame')
        loss,parts,matches=losses(matcher,pred,gt)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError('nonfinite GT loss before update')
        loss.backward()
        gn=torch.nn.utils.clip_grad_norm_(adapter.parameters(),1.,error_if_nonfinite=True)
        if a.mode=='smoke':
            before={k:v.detach().clone() for k,v in adapter.named_parameters()}
            adapter_grad=sum(float(v.grad.norm()) for v in adapter.adapt.parameters() if v.grad is not None)
            if adapter_grad<=0 or matches<=0 or any(v.grad is not None for v in model.parameters()):
                raise ValueError('real gradient or frozen parent contract failed')
            if raw1 is not raw or any(not torch.equal(base[k],native[k]) for k in ('pred_boxes','pred_logits')):
                raise ValueError('enabled side branch changed original native predictions')
        optimizer.step()
        rec=dict(update=i+1,foreign_queries=len(ext['ids']),matches=matches,
                 loss=float(loss.detach()),parts=[float(v.detach()) for v in parts],gn=float(gn),
                 seconds=time.monotonic()-t)
        if a.mode=='smoke':
            delta=sum(float((v.detach()-before[k]).norm()) for k,v in adapter.named_parameters())
            if delta<=0:raise ValueError('unchanged adapter after update')
            rec.update(bypass_exact=True, baseline_candidate_rows=len(base_rows), model_frozen=True,
                       wbf_queries=int((ext['kinds']==0).sum()), raw_queries=int((ext['kinds']==1).sum()),
                       matched_gt=matches, gt=len(gt['labels']), adapt_grad=adapter_grad,
                       parameter_delta_l2_sum=delta, rows_raw=sum(len(v[2]) for v in raw),
                       trainable=sum(v.numel() for v in adapter.parameters()))
        stats.append(rec)
        if a.mode=='smoke' or (i+1)%20==0: print(json.dumps(rec),flush=True)
    done=dict(execution=a.mode, device=a.device, assignment='Hungarian[2,5,2]', gt='B700',
              train_images=len(keys), optimizer='AdamW 3e-4 WD=1e-4 clip=1',
              checkpoint_parent_sha=qf.PINS[qf.CK], qf_sha=QF_SHA,
              wall_s=time.monotonic()-t,cpu_s=time.process_time()-c,updates=stats)
    torch.save({'adapter':adapter.state_dict(),'optimizer':optimizer.state_dict(),
                'steps':a.steps,'rng':rng.get_state(),'parent':qf.PINS[qf.CK]},a.out/'last.pt')
    (a.out/'receipt.json').write_text(json.dumps(done,indent=2)+'\n')
    print(json.dumps({k:v for k,v in done.items() if k!='updates'}),flush=True)


if __name__=='__main__':
    main()

