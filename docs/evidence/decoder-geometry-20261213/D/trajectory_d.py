"""Same-query C4 trajectory: fixed final score/category/NMS membership, H600 subset only."""
import json, sys, time, resource
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from scipy.spatial.distance import cdist
from r9_cpu.d2_rt_duplicates_lib import nms
from r9_cpu.util import same_class_iou, iou_matrix
from e05_competition_eval import Box, valid_box, CLASSES
from postproc_eval import submit
import r38_r39_evaluate as E
import r15_score as P

keys = ('mAP50-95','AP50','AP75','AP90','AP95')
names = ('L5','L4','L3','cross_back')
thrs = (.75, .90, .95)
data = Path('runs/research/decoder-trajectory-20261210')
def box(c, xy, p):
    a,b,x,y = map(float,xy)
    return Box(int(c), ((a+x)/2,(b+y)/2,x-a,y-b),float(p))

def crossings(x):
    dt = np.diff(x,axis=0)
    cross = (dt[0]*dt[1]<0) & (abs(dt[1])>abs(dt[0]))
    scale=np.maximum(x[-1,:,2:]-x[-1,:,:2],1/1024)
    strength = np.sum(abs(x[-1]-x[0])*cross/np.tile(scale,(1,2)),axis=1)
    return dt, cross, strength

def conditional(rows):
    # Reuse the historical relative-choice controls, now add true final LQE.
    # Different endpoint: does a direction reversal predict L4 > L5 on a common target?
    x = np.stack([r[1] for r in rows])
    z=rankdata(x,axis=0)/len(rows)
    d = cdist(z,z)/np.sqrt(z.shape[1])
    ss,cc,rr,dy,fold=np.array([r[0] for r in rows],float).T
    d[(ss[:,None]==ss[None]) | (cc[:,None]!=cc[None])] = np.inf
    j=d.argmin(1); i=np.arange(len(rows))
    m=(i<j)&(j[j]==i)&(d[i,j]<=.2)&(dy[i]!=dy[j])
    i,j=i[m],j[m]
    val=np.sign(rr[i]-rr[j])*np.sign(dy[i]-dy[j])
    def stats(v):
        return dict(n=len(v),correct=int((v>0).sum()),ties=int((v==0).sum()),
                    concordance=float((1+v.mean())/2) if len(v) else None)
    return dict(rows=len(rows), **stats(val), within_fold=[stats(val[(fold[i]==k)&(fold[j]==k)]) for k in range(5)])

def metrics(gt,pred):
    m=E.metrics(gt,pred)
    return {k:m[k] for k in keys}

def run(out):
    t=time.monotonic()
    spec=P.read('mmd_r38_r39_v16.json')
    raw=P.read(E.checked(Path('.'),spec['truth']))['truth']
    sample=P.read(data/'sample.json')
    stems=[r['stem'] for r in sample]
    truth=E.unpack({s:raw[s] for s in stems})
    assert len(raw)==600 and len(truth)==len(sample)==len({r['scene'] for r in sample})
    pred={k:{} for k in names}
    rows={}; pairs=[]; summary=[]; hits={k:[] for k in names}; delta5=[]; flags=[]
    for line in (data/'analysis02/rows.jsonl').read_text().splitlines():
        r=json.loads(line)
        rows.setdefault(r['stem'],[]).append(r)
    counts=dict(top=0,changed=0,changed_edges=0,invalid_fallback=0)
    with np.load(data/'capture.npz') as cap, np.load(out/'lqe.npz') as lqe:
        for a,s in enumerate(stems):
            c=cap[s+'_boxes'].astype(float)
            ids=cap[s+'_ids']; q=ids//12; cls=ids%12
            sc=cap[s+'_scores']
            xy=np.concatenate((c[:,:,:2]-c[:,:,2:]/2, c[:,:,:2]+c[:,:,2:]/2),-1)
            post=cap[s+'_post_boxes']
            assert np.max(abs(post-xy[-1,q]))<1e-6
            assert np.max(abs(1/(1+np.exp(-cap[s+'_logits'][q,cls]))-sc))<1e-6
            xy=xy.clip(0,1)
            dt, cross, strength=crossings(xy)
            raw=[box(k,u,v) for k,u,v in zip(cls,post.clip(0,1),sc)]
            rid={id(b):i for i,b in enumerate(raw)}
            final=submit(nms(list(filter(valid_box,raw)),.7),0)
            rr=np.array([rid[id(b)] for b in final],int); qq=q[rr]
            counts['top']+=len(rr)
            pred['L5'][s]=final
            for key,geom in [('L4',xy[1]),('L3',xy[0]), ('cross_back',np.where(cross,xy[1],xy[-1]))]:
                outrows=[]
                for b,j in zip(final,qq):
                    v=box(b.category,np.clip(np.asarray(b.xyxy)+(geom[j]-xy[-1,j]),0,1),b.confidence)
                    if not valid_box(v):
                        counts['invalid_fallback']+=1
                        v=b
                    if key=='cross_back':
                        counts['changed']+=int(cross[j].any() and v is not b)
                        counts['changed_edges']+=int(cross[j].sum()) if v is not b else 0
                    outrows.append(v)
                pred[key][s]=outrows
            gt=truth[s]; ix={k:same_class_iou(gt,pred[k][s]) for k in names}
            for k,x in ix.items():
                hits[k].extend(x.max(0) if x.shape[0] else np.zeros(len(gt)))
            if not gt: continue
            # Pin one target per winning L5 prediction at .50, score order.
            used=set()
            for r,j in enumerate(qq):
                g=next((u for u in np.argsort(-ix['L5'][r],kind='stable') if ix['L5'][r,u]>=.5 and u not in used),None)
                if g is None: continue
                used.add(g)
                target=gt[g]
                scale=np.maximum(np.tile(target.xywh[2:],2),1/1024)
                errs=abs(xy[:,j]-target.xyxy)/scale
                summary.append((dt[:,j]/scale,cross[j],errs))
                delta5.append([ix[k][r,g] for k in names]);flags.append(strength[j])
            # Historical P1 cluster support/margins; exact query ID from the old unique link.
            for r in rows.get(s,[]):
                j=r['query_id'];rank=r['candidate_rank'];cat=r['class_id']
                assert q[rank]==j and cls[rank]==cat
                gts=np.array([b.xyxy for b in gt if b.category==cat]).reshape(-1,4)
                z=iou_matrix(xy[:,j,:],gts)
                if not z.shape[1] or z[-1].max()<.5: continue
                g=z[-1].argmax()
                # LQE contributes one additional explicit control, not class scores used as a proxy.
                pairs.append(((a,cat,strength[j],z[1,g]-z[2,g],sample[a]['fold']),np.r_[r['controls'],lqe[s][j]]))
    def aggregate(bucket):
        gt={s:truth[s] for s in bucket}
        return {k:metrics(gt,{s:pred[k][s] for s in bucket}) for k in names}
    def turnover(values):
        q=np.asarray(values)
        return {str(t):dict(final=int((q[:,0]>=t).sum()),**{names[i]:dict(
            old_only=int(((q[:,i]>=t)&(q[:,0]<t)).sum()),final_only=int(((q[:,i]<t)&(q[:,0]>=t)).sum()))
            for i in (1,2,3)}) for t in thrs}
    dt,cross,err=(np.stack(x) for x in zip(*summary))
    prev,last=np.moveaxis(dt,1,0)
    def edge(metric):
        return dict(n=int(metric.sum()),by_ltrb=metric.sum(axis=0).tolist())
    ap=aggregate(stems)
    pc={k:E.metrics(truth,pred[k])['per_class'] for k in ('L3','L5')}
    contribution={cl:100*(pc['L3'][cl]['AP50-95']-pc['L5'][cl]['AP50-95'])/len(CLASSES) for cl in CLASSES}
    d5=np.asarray(delta5)
    risk=np.array(flags)
    rank_auc={}
    for tcut in thrs:
        oldonly=(d5[:,1]>=tcut)&(d5[:,0]<tcut)
        newonly=(d5[:,0]>=tcut)&(d5[:,1]<tcut)
        v=risk[oldonly,None]-risk[None,newonly]
        rank_auc[str(tcut)]=float((1+np.sign(v).mean())/2) if v.size else None
    classes={k:sum(b.category==i for v in truth.values() for b in v) for i,k in enumerate(CLASSES)}
    result=dict(status='subset only',images=len(stems),L3_delta_pp_contributions=contribution,gt=classes,counts=counts,
        metrics=ap,delta_pp={k:{m:100*(ap[k][m]-ap['L5'][m]) for m in keys} for k in names[1:]},
        folds=[aggregate([r['stem'] for r in sample if r['fold']==f]) for f in range(5)],
        gt_cover=turnover(np.stack(list(hits.values()),axis=1)),matched_q=len(summary),same_query=turnover(delta5),
        edge=dict(median_step_ltrb_gtunits=np.median(abs(dt),axis=0).tolist(),
            step_smaller=edge(abs(last)<abs(prev)),same_direction=edge(last*prev>0),reversed=edge(last*prev<0),
            positive_step=edge(last>0),negative_step=edge(last<0),L5_better=edge(err[:,2]<err[:,1]),
            L4_better=edge(err[:,2]>err[:,1]),cross=edge(cross),
            cross_L4_better=edge(cross&(err[:,2]>err[:,1])),cross_L5_better=edge(cross&(err[:,2]<err[:,1]))),
        reversal_auc_on_turnovers=rank_auc,matched_controls=conditional(pairs),
        seconds=time.monotonic()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    P.write(out/'trajectory_d.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('folds','metrics')}))

if __name__=='__main__':
    run(Path(sys.argv[1]))
