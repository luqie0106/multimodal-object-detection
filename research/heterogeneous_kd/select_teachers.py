"""Bounded H600 teacher decision. Evaluation only; never training targets."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import argparse,hashlib,json,sys,time,resource,itertools,socket
from pathlib import Path

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def main(a):
    if socket.gethostname()!='luqie-TX-linux' or a.out.exists():raise RuntimeError('TX only, unique output')
    root=a.root;sys.path[:0]=[str(root),str(root/'runs/ops/spatial-edge-20261207/inputs/source')]
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    import r15_score as P
    import r38_r39_evaluate as E
    from r9_cpu.util import same_class_iou,iou_matrix
    from e05_competition_eval import validation_images
    start=time.monotonic();spec=P.read(root/'mmd_r38_r39_v16.json')
    stems=[p.stem for p in validation_images(E.checked(root,spec['manifest']),root)]
    truth,dims=E.truth_inputs(root,spec,stems)
    if len(stems)!=600 or sum(map(len,truth.values()))!=4028:raise ValueError('H600 identity')
    inputs=json.loads(a.inputs.read_text());banks={};sources={}
    for name,rec in inputs.items():
        p=root/rec['path']
        if sha(p)!=rec['sha256']:raise ValueError('candidate SHA '+name)
        if name=='ECDet':
            data=P.read(p);bank=E.unpack(data['rows'])
            if set(bank)!=set(stems) or any(len(v)>300 for v in bank.values()):raise ValueError('ECDet rows')
        else:bank=P.read_candidate_rows(p,stems,max_rows=3600)
        if name=='LT':
            for s,rows in bank.items():
                if len(rows)!=3600:raise ValueError('LT shape')
                for i in range(0,3600,12):
                    g=rows[i:i+12]
                    if [b.category for b in g]!=list(range(12)) or any(b.xywh!=g[0].xywh for b in g):raise ValueError('LT group')
            bank={s:sorted(v,key=lambda b:-b.confidence)[:300] for s,v in bank.items()}
        banks[name]=bank;sources[name]={**rec,'actual_sha256':sha(p)}
    combos=[('LT','C4'),('LT','ECDet'),('C4','ECDet')]
    q={k:[] for k in banks};res={k:[] for k in banks};matched={k:[] for k in banks};cons={'+'.join(c):[] for c in combos};gt_rows=[]
    for stem in stems:
        gt=truth[stem];gx=np.asarray([g.xyxy for g in gt]);n=len(gt)
        if not n:continue
        per={}
        for name,bank in banks.items():
            preds=bank[stem];m=same_class_iou(gt,preds)
            idx=m.argmax(0);qual=m.max(0);xy=np.asarray([b.xyxy for b in preds])
            q[name].extend(qual.tolist());widths=np.asarray([g.xywh[2:] for g in gt])
            res[name].extend(((xy[idx]-gx)/np.tile(widths,(1,2))).tolist())
            # One-to-one candidate-row proxy. Does not reconstruct native query IDs.
            rr,cc=linear_sum_assignment(np.where(m>=.5,1-m,1e6));chosen={int(c):xy[r] for r,c in zip(rr,cc) if m[r,c]>=.5}
            per[name]=chosen;matched[name].extend([j in chosen for j in range(n)])
        for c in combos:
            for j in range(n):
                bs=[per[t].get(j) for t in c]
                if any(b is None for b in bs) or iou_matrix(np.stack(bs),np.stack(bs)).min()<.7:
                    cons['+'.join(c)].append(None);continue
                avg=np.mean(bs,0);qual=float(iou_matrix(avg[None],gx[j:j+1])[0,0])
                cons['+'.join(c)].append(qual)
        for g in gt:
            area=g.xywh[2]*dims[stem][0]*g.xywh[3]*dims[stem][1]
            gt_rows.append({'stem':stem,'class':g.category,'size':'small' if area<32**2 else 'medium' if area<96**2 else 'large'})
    q={k:np.array(v) for k,v in q.items()};res={k:np.array(v) for k,v in res.items()};s=q['student'];total=len(s)
    def correlation(x,y):
        return [float(np.corrcoef(x[:,i],y[:,i])[0,1]) if x[:,i].std()>0 and y[:,i].std()>0 else None for i in range(4)]
    result={'scope':'H600 evaluation/hypothesis only; historic selection and shared-scene limitations. GT-best is not 1:1 recall or AP; consensus is sparse candidate-row geometric proxy, NOT native-query/full-response/gradient-gated Train1400 coverage.',
      'images':600,'gt':total,'sources':sources,'script_sha256':sha(__file__),'input_sha256':sha(a.inputs),'candidate_budget':300,'teachers':{},'pairs':{},'no_gpu':True,'no_training':True,'no_test1000':True}
    for name in ('LT','C4','ECDet'):
        common=(s>=.5)&(q[name]>=.5);x=res['student'][common];y=res[name][common]
        result['teachers'][name]={'better_student_by_002':int((q[name]>s+.02).sum()),'worse_by_002':int((s>q[name]+.02).sum()),'common_iou50':int(common.sum()),'same_error_direction':float(((x*y).sum(-1)>0).mean()),'edge_residual_corr':correlation(x,y)}
    for c in combos:
        name='+'.join(c);v=cons[name];valid=np.array([x is not None for x in v]);cq=np.array([0 if x is None else x for x in v]);common=(q[c[0]]>=.5)&(q[c[1]]>=.5);x=res[c[0]][common];y=res[c[1]][common]
        result['pairs'][name]={'union':{},'consensus_proxy':{'all_gt_denominator':total,'accepted':int(valid.sum()),'fraction':float(valid.mean()),'better_student_002':int((valid&(cq>s+.02)).sum()),'thresholds':{str(t):int((valid&(s<t)&(cq>=t)).sum()) for t in (.75,.9,.95)}},'common_iou50':int(common.sum()),'same_error_direction':float(((x*y).sum(-1)>0).mean()),'edge_residual_corr':correlation(x,y),'residual_disagreement_rms':float(np.sqrt(np.mean((x-y)**2)))}
        for t in (.75,.9,.95):
            hit=(s<t)&(np.maximum(q[c[0]],q[c[1]])>=t)
            omitted=next(n for n in ('LT','C4','ECDet') if n not in c)
            extra=(s<t)&(np.maximum(q[c[0]],q[c[1]])<t)&(q[omitted]>=t)
            result['pairs'][name]['union'][str(t)]={'student_missing':int((s<t).sum()),'covers_student_missing':int(hit.sum()),'third_teacher_extra_geometry':int(extra.sum()),'by_size':{z:int((hit&np.array([r['size']==z for r in gt_rows])).sum()) for z in ('small','medium','large')}}
    result.update(seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        dependency_sha256={str(Path(m.__file__)):sha(m.__file__) for m in (P,E)})
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps({'status':'complete','seconds':result['seconds'],'pairs':result['pairs']}))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--inputs',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
