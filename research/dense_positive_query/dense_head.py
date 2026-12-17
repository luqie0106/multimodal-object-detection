"""67e6ee7 §B: shared FCOS-style class-agnostic dense loss, training only."""
from collections import Counter
import math


def assignment(batch, shapes, collect_owners=False):
    """Generate targets from augmented normalized cxcywh in original target order.

    Work is sparse: <=16 grid cells per GT, not a points × GT matrix.
    Returns per-level flat sites, xyxy targets, and center coordinates.
    """
    stats = Counter()
    positives = [[] for _ in shapes]
    lineage = [[] for _ in shapes]
    for im, labels in enumerate(batch):
        for layer, (h, w, s) in enumerate(shapes):
            owners = {}
            eligible = {}
            for j, (cx, cy, bw, bh) in enumerate(labels):
                if not all(map(math.isfinite, (cx, cy, bw, bh))):
                    raise FloatingPointError("Nonfinite augmented GT")
                x0 = max(0., (cx-bw/2)*1024)
                y0 = max(0., (cy-bh/2)*1024)
                x1 = min(1024., (cx+bw/2)*1024)
                y1 = min(1024., (cy+bh/2)*1024)
                dx, dy = x1-x0, y1-y0
                if min(dx,dy) <= 0.:
                    if not layer:
                        stats['invalid_skipped_for_aux_only'] += 1
                    continue
                long, short = max(dx, dy), min(dx, dy)
                if s != (8 if long < 64 else 16 if long < 128 else 32):
                    continue
                area = dx * dy
                xc, yc = (x0+x1)/2, (y0+y1)/2
                box = (x0,y0,x1,y1)
                group = ('all',f'stride{s}') + (('thin_lt8',) if short < 8 else ())
                eligible[j] = group
                for y in range(max(0, math.ceil(max(y0,yc-1.5*s)/s-.5)),
                               min(h-1, math.floor(min(y1,yc+1.5*s)/s-.5))+1):
                    for x in range(max(0, math.ceil(max(x0,xc-1.5*s)/s-.5)),
                                   min(w-1, math.floor(min(x1,xc+1.5*s)/s-.5))+1):
                        q = y*w+x
                        previous = owners.get(q)
                        if previous is None or area < previous[0]:
                            owners[q] = (area,j,box,(s*(x+.5),s*(y+.5)))
                        elif previous[0] == area:
                            assert previous[1] < j
            won = Counter(v[1] for v in owners.values())
            for j, groups in eligible.items():
                for g in groups:
                    stats[g+'_gt'] += 1
                    stats[g+'_one'] += int(won[j]>=1)
                    stats[g+'_two'] += int(won[j]>=2)
            positives[layer].extend((im*h*w + q,box,center) for q,(_,_,box,center) in owners.items())
            if collect_owners:
                lineage[layer].extend((im,q,j) for q,(_,j,_,_) in owners.items())
    stats['positive_sites'] = sum(map(len,positives))
    return (positives,stats,lineage) if collect_owners else (positives,stats)


def create(torch):
    nn=torch.nn
    out=nn.Sequential(nn.Conv2d(256,64,1), nn.Conv2d(64,64,3,padding=1),
                      nn.GroupNorm(8,64), nn.SiLU(), nn.Conv2d(64,5,1))
    nn.init.constant_(out[-1].bias[:1],math.log(.01/.99))
    return out


def auxiliary(torch, head, features, targets, collect_owners=False):
    F=torch.nn.functional
    shapes = [(x.shape[2],x.shape[3],s) for x,s in zip(features,(8,16,32))]
    assert len(features)==3 and shapes==[(128,128,8),(64,64,16),(32,32,32)]
    assert all(x.shape[:2]==(len(targets),256) and x.requires_grad for x in features)
    out=assignment([t['boxes'].detach().cpu().tolist() for t in targets],shapes,collect_owners)
    raw,counts=out[:2]
    proposals=[]
    focal=giou=0.
    for lev,(feat,pos,(_,_,stride)) in enumerate(zip(features,raw,shapes)):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            logits=head(feat)
        with torch.autocast('cuda',enabled=False):
            z=logits.float().permute(0,2,3,1).reshape(-1,5)
            q=z[:,0]
            label=torch.zeros_like(q)
            if pos:
                ids,xy,ct=zip(*pos)
                idx=torch.tensor(ids,device=z.device,dtype=torch.long)
                gt=z.new_tensor(xy)
                ctr=z.new_tensor(ct)
                label[idx]=1
                d=F.softplus(z[idx,1:])*stride
                b=torch.cat((ctr-d[:,:2],ctr+d[:,2:]),dim=1)
                if collect_owners:
                    # Carries predictions (not the target box) and original assignment IDs.
                    proposals.append((lev,out[2][lev],z[idx,0].detach(),b.detach()/1024.))
                size=lambda lo,hi:(hi-lo).clamp_min(0.).prod(1)
                inter=size(torch.maximum(b[:,:2],gt[:,:2]),torch.minimum(b[:,2:],gt[:,2:]))
                union=size(b[:,:2],b[:,2:])+size(gt[:,:2],gt[:,2:])-inter
                hull=size(torch.minimum(b[:,:2],gt[:,:2]),torch.maximum(b[:,2:],gt[:,2:]))
                giou=giou+(1-(inter/union-(hull-union)/hull)).sum()
            entropy=F.binary_cross_entropy_with_logits(q,label,reduction='none')
            p=q.sigmoid()
            pt=p*label+(1-p)*(1-label)
            alpha=.25*label+.75*(1-label)
            focal=focal+(alpha*(1-pt).square()*entropy).sum()
    positive=max(1,counts['positive_sites'])
    pair=(.5*(focal+giou)/positive,counts)
    return (*pair,proposals) if collect_owners else pair
