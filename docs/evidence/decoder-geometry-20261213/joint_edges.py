"""C4 retrospective late-step diagnostic. CPU, fixed scores, no head fitting or new inference.
From the pinned TX checkout: python -B joint_edges.py D_lqe.npz out.json [4|3]
"""
import json, os, resource, sys, time
from collections import defaultdict
from pathlib import Path
start, cpu = time.monotonic(), time.process_time()
root = Path.cwd()
sys.path.insert(0, str(root))
import numpy as np
from scipy.special import softmax
from scipy.stats import rankdata
import r15_score as P
import r38_r39_evaluate as E
from e05_competition_eval import Box, iou
from postproc_eval import submit
from r9_cpu.d2_rt_duplicates_lib import nms

# TX pinned dfine_utils.py:9-39,121-129; EMA up=.5, reg_scale=8, reg_max=32.
pos = 5.**(np.arange(1,16)/15.) - 1.
support = np.r_[-8., -pos[::-1], 0., pos, 8.]
side = np.array([-1.,-1.,1.,1.])
keys = ['mAP50-95','AP50','AP75','AP90','AP95']

def offsets(box5, corners):
    p = softmax(corners.astype(float), axis=-1)
    mu = (p * support).sum(-1)
    # w5 = w_ref * (1+(mu_l+mu_r)/8). No need for the missing ref center.
    unit = box5[:,2:] / (8. + mu[:,:2] + mu[:,2:])
    d = (support - mu[...,None]) * (unit[:,[0,1,0,1]] * side)[...,None]
    sigma = np.sqrt((p * d**2).sum(-1))
    return p,d,sigma

def mass(p,d,step):
    # Relative to the current edge, which atoms are nearer the selected prior edge?
    return (p * (2*d*step[...,None] > step[...,None]**2)).sum(-1)

def box(c, a, score):
    return Box(int(c),tuple(np.r_[(a[:2]+a[2:])/2, a[2:]-a[:2]]),float(score))

def alternate(base,target,mask):
    y=np.where(mask,target,base)
    return y if np.all(y[2:]>y[:2]) else base

def crossings(base,new):
    a,b=np.asarray(base),np.asarray(new)
    return {str(t):dict(gain=int(((a<t)&(b>=t)).sum()),loss=int(((a>=t)&(b<t)).sum()))
            for t in (.75,.90,.95)}

def auc(y,x):
    n=int(y.sum()); m=len(y)-n
    return float((rankdata(x)[y].sum()-n*(n+1)/2)/(n*m)) if n*m else None

def conditional(x,controls,fold):
    # Label-free scene cross-fitting: regress signal ranks only, never a GT target.
    r=rankdata(x)/len(x)
    z=np.column_stack([rankdata(v)/len(x) for v in controls.T])
    out=np.empty_like(r)
    for f in np.unique(fold):
        test=fold==f
        out[test]=r[test]-z[test]@np.linalg.lstsq(z[~test],r[~test],rcond=1e-9)[0]
    return out

def edge_stats(edge):
    a=np.asarray(edge)
    scene,f,cls,j,score,lqe,w,h,delta34,delta45,sd,p,mir,err,prev_err,old,new,distance,passed=a.T
    good=prev_err<err
    reverse=delta34*delta45<0
    ctrl=np.column_stack([np.ones(len(a)),score,lqe,w,h,delta34,delta45,abs(delta34),abs(delta45),
                           reverse,np.eye(4)[j.astype(int),1:],np.eye(12)[cls.astype(int),1:]])
    sdres=conditional(sd,ctrl,f)
    pres=conditional(p,np.c_[ctrl,sd],f)
    def stats(x):
        return dict(abs_error_spearman=float(np.corrcoef(rankdata(err),rankdata(x))[0,1]),
                    previous_better_auc=auc(good,x),
                    fold_auc=[auc(good[f==k],x[f==k]) for k in range(5)],
                    strict_cross_auc={str(t):auc((new>=t)[idx],x[idx])
                                      for t in (.75,.90,.95) for idx in [(new>=t)!=(old>=t)]})
    def group(mask):
        return dict(n=int(mask.sum()),prev_better=int(good[mask].sum()),
                    strict_overshoot=int((mask & good & (passed>0)).sum()),
                    shift_fraction_p50_p95=list(map(float,np.quantile(distance[mask],[.5,.95]))),
                    prev_worse=int((prev_err[mask]>err[mask]).sum()),
                    one_edge_cross=crossings(old[mask],new[mask]))
    return dict(all=group(j>=0),reverse=group(reverse),mass=group(p>.5),mirror=group(mir>.5),
                spread=stats(sd),spread_after_controls=stats(sdres),directional=stats(p),
                directional_after_controls_and_spread=stats(pres))

def run(lqe_path,layer):
    k0=layer-3
    assert k0 in (0,1)
    data=root/'runs/research/decoder-trajectory-20261210'
    sample=P.read(data/'sample.json')
    source=np.load(data/'capture.npz')
    lqe_bank=np.load(lqe_path)
    spec=P.read(root/'mmd_r38_r39_v16.json')
    stems=[Path(x).stem for x in E.checked(root,spec['manifest']).read_text().splitlines() if x]
    fullgt=E.asset_bank(root,spec['truth'],stems)
    gt={r['stem']:fullgt[r['stem']] for r in sample}
    c4=P.read(root/'runs/ops/rpsb-final60-pool-20261208/attempt-06/results/manifest.json')['inputs']['C4']
    native=E.asset_bank(root,c4,stems)
    pairs=defaultdict(list)
    for row in (data/'analysis02/rows.jsonl').read_text().splitlines():
        r=json.loads(row);pairs[r['stem']].append(r)
    arms={k:{} for k in ('final','reverse','mirror','mass')}
    changes=defaultdict(int);edges=[];wf=[];errmax=0.
    for i,rec in enumerate(sample):
        s=rec['stem']; seq=source[s+'_boxes'].astype(float)
        b=seq[:,:,[0,1,0,1]]+side*seq[:,:,[2,3,2,3]]*.5
        p,d,sd=offsets(seq[2],source[s+'_corners'])
        top=source[s+'_ids']; qids=top//12; scores=source[s+'_scores']
        xy=source[s+'_post_boxes'].clip(0,1)
        assert np.max(abs(xy-b[2,qids].clip(0,1))) < 1e-6
        lqe=lqe_bank[s]
        raw=[box(c,a,score) for c,a,score in zip(top%12,xy,scores)]
        qmap={id(r):q for r,q in zip(raw,qids)}
        live=submit(nms([r for r in raw if min(r.xywh[2:])>0],.7),0)
        arms['final'][s]=live
        for k in arms:
            if k!='final': arms[k][s]=[]
        used=set()
        for r in live:
            q=qmap[id(r)]; final=np.array(r.xyxy)
            step=b[k0,q]-b[2,q]
            last=b[2,q]-b[1,q]
            earlier=b[1,q]-b[0,q]
            prev=(final+step).clip(0,1)
            prob=mass(p[q],d[q],step); mirror=mass(p[q],d[q],-step)
            gates={'reverse':earlier*last<0,'mirror':mirror>.5,'mass':prob>.5}
            for k,gate in gates.items():
                x=alternate(final,prev,gate)
                changes[k]+=int(np.any(x!=final))
                arms[k][s].append(box(r.category,x,r.confidence))
            # Symmetric common-target diagnostic only. AP above always includes every row.
            hit,idx=max(((max(iou(final,t.xyxy),iou(prev,t.xyxy)),idx) for idx,t in enumerate(gt[s])
                         if t.category==r.category and idx not in used),default=(0,None))
            if hit < .5: continue
            used.add(idx)
            target=np.array(gt[s][idx].xyxy); old=iou(final,target)
            for j in range(4):
                if prev[j]==final[j]:continue
                trial=final.copy();trial[j]=prev[j]
                scale=r.xywh[2+j%2]
                edges.append([i,rec['fold'],r.category,j,r.confidence,lqe[q],*r.xywh[2:],
                              earlier[j]/scale,last[j]/scale,sd[q,j],prob[j],mirror[j],
                              abs(target[j]-final[j]),abs(target[j]-prev[j]),old,iou(trial,target),abs(prev[j]-final[j])/scale,
                              int((target[j]-prev[j])*(target[j]-final[j])<0)])
        # Restore exact historical WBF geometry from the signed residual in analyze02.py.
        for row in pairs[s]:
            q=row['query_id'];v=native[s][row['cache_row']]; a=np.array(v.xyxy)
            assert qids[row['candidate_rank']]==q and v.category==row['class_id']
            g=a-np.asarray(row['controls'][11:15])*np.maximum(np.array(v.xywh)[[2,3,2,3]],1/1024)
            target=max((t.xyxy for t in gt[s] if t.category==v.category),key=lambda t:iou(g,t))
            old=iou(g,target)
            errmax=max(errmax,abs(old-row['fused_iou']),abs(iou(a,target)-row['native_iou']))
            # Recenter earlier layer and support offsets on historical C4; no claim of exact cross-run query IDs.
            towards=g-a
            keep_prev=2*(b[k0,q]-b[2,q])*towards<towards**2
            keep_dist=mass(p[q],d[q],towards)<.5
            masks=[keep_prev,keep_dist,keep_prev&keep_dist]
            wf.append([old,iou(a,target),*[iou(alternate(g,a,m),target) for m in masks]])
    assert errmax<1e-7
    details={}
    def score(rows,sel,label=None):
        y=E.metrics({s:gt[s] for s in sel},{s:rows[s] for s in sel})
        if label: details[label]=y['per_class']
        return {k:y[k] for k in keys}
    whole={k:score(v,gt,k) for k,v in arms.items()}
    class_pp={k:{c:100*(v[c]["AP50-95"]-details["final"][c]["AP50-95"])/12 for c in v}
              for k,v in details.items() if k in ("mass","reverse")}
    def delta(u,v):
        return {k:100*(u[k]-v[k]) for k in keys}
    folds=[]
    for f in range(5):
        sel=[r['stem'] for r in sample if r['fold']==f]
        folds.append(delta(score(arms['mass'],sel),score(arms['final'],sel)))
    wf=np.asarray(wf)
    return dict(rollback_layer=layer,scope='C4 Final100 EMA, historical 100 scenes from H600, no GT fitting or GPU',
                input_sha256=dict(capture=P.sha(data/'capture.npz'),gt=spec['truth']['sha256'],c4=c4['sha256'],
                                  pairs=P.sha(data/'analysis02/rows.jsonl'),lqe=P.sha(lqe_path)),
                n_gt=sum(map(len,gt.values())),n_live=sum(map(len,arms['final'].values())),changed_boxes=dict(changes),
                final_ap=whole['final'],delta_pp={k:delta(v,whole['final']) for k,v in whole.items() if k!='final'},
                mass_fold_delta_pp=folds,contribution_pp=class_pp,edges=edge_stats(edges),
                historical_wbf=dict(n=len(wf),iou_replay_max_err=errmax,
                                 crossing_vs_fused={k:crossings(wf[:,0],a) for k,a in
                                 zip(('native','prev_vote','dist_vote','joint'),wf.T[1:])}))
if __name__=='__main__':
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    out=run(Path(sys.argv[1]),int(sys.argv[3]) if len(sys.argv)>3 else 4)
    out['wall_s']=time.monotonic()-start;out['cpu_s']=time.process_time()-cpu
    out['peak_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    Path(sys.argv[2]).write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')

