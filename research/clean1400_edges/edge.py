"""§2: direct, source-bound four-edge targets and spatial patch strips (no torch)."""
from collections import Counter
from hashlib import sha256
import gzip,json,math
from pathlib import Path
import numpy as np

CATS=(0,2,5)  # person, animal, bicycle (E05 immutable IDs)
FLOOR=.05
SEED=1400
BINS=np.arange(-4,5,dtype=np.float64)*.02
SCALE=1.5
SIZE=320
PATCH=16
GRID=20
FACE=(1,1,-1,-1)  # x/y inward sign for left/top/right/bottom
TANGENT=(.125,.375,.625,.875)
NORMAL=(.025,.075)
PLANS={
 'positive':('runs/research/r19-lf-e0-20261215a/inputs/B.json','75abddeb667e48ec0f2065b59aae091b17f530c2e5cbe535092d7d3c433f0ddc'),
 'plan':('runs/research/align_next_p1_corrected_20261209/plan.json','8fbac5c75d662c69bbab4e2a407660a37a2eca0f4b451c14e5bc3a63f1583ac7'),
 'H':('runs/research/clean1400-base-s0-20261218a/output/Clean1400-25.json.gz','3bfd21efa61a6d4390dda8ea13728ae3dc9da0aed6a4266fd6398fbba34ba2b4')}

def digest(path):
    h=sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def read_pinned(root,k):
    rel,h=PLANS[k];p=root/rel
    if digest(p)!=h:raise ValueError('asset changed: '+rel)
    fn=gzip.open if p.suffix=='.gz' else open
    with fn(p,'rt',encoding='utf8') as f:return json.load(f)

def box_xyxy(r,W,H):
    c,x,y,w,h,s=r
    q=np.array([(x-w/2)*W,(y-h/2)*H,(x+w/2)*W,(y+h/2)*H],dtype=np.float64)
    if not np.isfinite(q).all() or q[2]<=q[0] or q[3]<=q[1]:raise ValueError('nonpositive proposal')
    return q

def ious(b,q):
    q=np.asarray(q).reshape(-1,4)
    a=np.prod(np.maximum(0,np.minimum(b[2:],q[:,2:])-np.maximum(b[:2],q[:,:2])),axis=1)
    return a/(np.prod(b[2:]-b[:2])+np.prod(q[:,2:]-q[:,:2],axis=1)-a)

def axes(b):
    w,h=b[2:]-b[:2]
    return np.array([w,h,w,h])

def crop_rect(b,wh):
    b=np.asarray(b,dtype=np.float64)
    c=(b[:2]+b[2:])/2; half=(b[2:]-b[:2])*SCALE/2
    x,y=np.maximum(0,np.floor(c-half)).astype('int64')
    X,Y=np.minimum(wh,np.ceil(c+half)).astype('int64')
    if X<=x or Y<=y:raise ValueError('nonpositive pixel crop')
    return tuple(map(int,(x,y,X,Y)))

def coordinates(b,rect):
    """[edge,inside-or-outside,tangent-quarter,normal-sample,xy] patch index."""
    b=np.asarray(b,dtype=np.float64)
    xy=np.empty((4,2,4,2,2),dtype=np.float64)
    for e in range(4):
        axis=e%2;tangent=1-axis
        for j,f in enumerate(TANGENT):
            for k,u in enumerate(NORMAL):
                for m,sign in enumerate((1,-1)):
                    p=xy[e,m,j,k]
                    p[axis]=b[e]+sign*FACE[e]*axes(b)[e]*u
                    p[tangent]=b[tangent]+(b[tangent+2]-b[tangent])*f
    lo=np.array(rect[:2]);extent=np.array(rect[2:])-lo
    # PIL resize is in continuous pixel-edge coordinates. A ViT patch's first
    # center is 8 pixels into the 320 crop; align_corners=False equivalent.
    uv=(xy-lo)*(SIZE/PATCH)/extent-.5
    visible=((uv>=0)&(uv<=GRID-1)).all(axis=(1,2,3,4))
    return uv,visible

def gather(grid,uv,visibility):
    """Fuse strip means and their signed differences; keep all four segments."""
    a=np.asarray(grid,dtype=np.float32)
    if a.ndim!=3 or a.shape[:2]!=(GRID,GRID) or not np.isfinite(a).all():raise ValueError('expected normed 20×20 spatial map')
    y=np.zeros((4,12*a.shape[-1]),np.float32)
    for e in np.flatnonzero(visibility):
        xx,yy=uv[e,...,0],uv[e,...,1]
        i,j=np.floor(xx).astype(int),np.floor(yy).astype(int)
        I,J=np.minimum(i+1,GRID-1),np.minimum(j+1,GRID-1)
        X,Y=(xx-i)[...,None],(yy-j)[...,None]
        samples=(1-X)*(1-Y)*a[j,i]+X*(1-Y)*a[j,I]+(1-X)*Y*a[J,i]+X*Y*a[J,I]
        inside,outside=samples.mean(2)
        y[e]=np.concatenate([inside,outside,inside-outside],axis=-1).ravel()
    return y

def offset_target(b,gt):
    residual=FACE*(np.asarray(gt)-b)/axes(b)
    # Explicit saturation at existing extreme bins; lower index only for exact ties.
    j=np.abs(np.clip(residual,-.08,.08)[:,None]-BINS[None,:]).argmin(1)
    return residual,j

def stable_jitter(b,stem,row):
    hx=sha256(f'{SEED}:{stem}:{row}'.encode()).digest()[0]
    sign=np.array([1 if hx&(1<<k) else -1 for k in range(4)])
    return b+.06*axes(b)*sign

def items_B(root):
    plan={r['stem']:r for r in read_pinned(root,'plan')['records']}
    rows=read_pinned(root,'positive')['rows']
    if len(rows)!=700 or sum(map(len,rows.values()))!=209996 or len(plan)!=1400 or not set(rows)<=set(plan):
        raise ValueError('B700 population not exact')
    out=[];summary=Counter();groups={}
    for s,rr in rows.items():
        r=plan[s]; wh=(r['width'],r['height'])
        groups[s]=(r['group'],r['valid_fold']);matched=set()
        gs={c:[(i,g['xyxy']) for i,g in enumerate(r['boxes']) if g['class_id']==c] for c in CATS}
        for j in sorted(range(len(rr)),key=lambda i:-rr[i][5]):
            p=rr[j];c=int(p[0])
            if c not in gs or p[5]<FLOOR:continue
            summary['candidate_floor']+=1
            if not gs[c]:continue
            b=box_xyxy(p,*wh)
            q=ious(b,[a[1] for a in gs[c]])
            o=np.argsort(-q,kind='stable');k=o[0]
            if q[k]<.50:continue
            if len(o)>1 and q[k]-q[o[1]]<.10:summary['ambiguous']+=1;continue
            g,gt=gs[c][k]
            if g in matched:summary['already_claimed']+=1;continue
            matched.add(g); summary[f'original_{c}']+=1
            for variant,a in enumerate((b,stable_jitter(b,s,j))):
                crop=crop_rect(a,wh);_,m=coordinates(a,crop)
                resid,label=offset_target(a,gt)
                summary['visible_edges']+=int(m.sum())
                summary['extreme_labels']+=int((m&(np.abs(resid)>.08)).sum())
                out.append(dict(stem=s,ordinal=j,c=c,variant=variant,gt_ordinal=g,filename=r['name'],
                  rgb_sha=r['rgb_sha256'],xyxy=a.tolist(),crop=crop,wh=wh,visible=m.tolist(),
                  buckets=label.tolist(),group=r['group'],fold=r['valid_fold']))
    if any(len({f for g,f in groups.values() if g==k})!=1 for k,_ in groups.values()):raise ValueError('B scene overlap in fold manifest')
    summary['matched_instances']=len(out)//2; summary['crop_examples']=len(out);summary['B_images']=len(rows)
    return out,summary

def query_rows(root):
    from e05_competition_eval import validation_images
    spec=json.loads((root/'mmd_r38_r39_v16.json').read_bytes())
    d=spec['manifest'];p=root/d['path']
    if digest(p)!=d['sha256']:raise ValueError('H600 ordered image witness')
    view=root/'datasets/Train2000'
    im=validation_images(p,view); files={v.stem:v.name for v in im}
    r=spec['dimensions'];fp=root/r['path']
    if digest(fp)!=r['sha256']:raise ValueError('H600 dimensions witness')
    wh=json.loads(fp.read_bytes())
    s0=read_pinned(root,'H')
    if list(s0)!=list(files) or len(files)!=600 or sum(map(len,s0.values()))!=59973:
        raise ValueError('held-out S0 universe changed')
    out=[];ct=Counter()
    for s,rows in s0.items():
        size=wh[s]
        for j,p in enumerate(rows):
            c=int(p[0])
            if c not in CATS or p[5]<FLOOR:continue
            b=box_xyxy(p,*size)
            other=[box_xyxy(q,*size) for k,q in enumerate(rows) if k!=j and q[0]==c and q[3]>0 and q[4]>0]
            if other:
                a=np.asarray(other)
                ctr=(a[:,:2]+a[:,2:])/2
                if np.any(((ctr>=b[:2])&(ctr<=b[2:])).all(1)&(ious(b,a)<.8)):
                    ct['crowd_guard']+=1;continue
            crop=crop_rect(b,size);_,m=coordinates(b,crop)
            if not m.any():ct['all_edges_invisible']+=1;continue
            out.append(dict(stem=s,ordinal=j,c=c,filename=files[s],xyxy=b.tolist(),crop=crop,wh=size,visible=m.tolist()))
            ct[f'eval_{c}']+=1
    ct['query_crops']=len(out)
    return s0,out,ct

def decode(row,bins):
    b=np.asarray(row['xyxy'],dtype=np.float64)
    move=np.asarray(bins,dtype=np.float64)*.5*FACE*axes(b)
    move[np.logical_not(row['visible'])]=0.
    z=b+move
    W,H=row['wh']
    if (not np.isfinite(z).all() or np.any(z[2:]<=z[:2]) or
       np.any(z[:2]<0) or z[2]>W or z[3]>H):return None
    if np.array_equal(z,b):return None
    return (float((z[0]+z[2])/2/W),float((z[1]+z[3])/2/H),float((z[2]-z[0])/W),float((z[3]-z[1])/H))
