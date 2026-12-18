"""One candidate-only, owner-authorized R14/R44 paired migration over sealed Clean1400 S0."""
import ast
from collections import Counter
import gzip
import json
import math
import os
import resource
import sys
from pathlib import Path
from time import monotonic, process_time

from export_final6 import atomic, digest, verify
from score_s0_base import ROOT, SPEC_HASH, PINS, IMSHA, rd
from s0_core import IDS, WT, numeric_bank, stream_mapping

BASE=ROOT/'runs/research/clean1400-base-s0-20261218a'
BASE_PIN={
    'terminal.json':'35a9ff14a15327e513c35c8b0ab32a7ba48a047f2a5cfccd9068d3ed07fb4b2b',
    'output/complete.json':'941bcae2df11cd7602d6d7bafe8cfe27e044a3f67316e39b9c8f43adba16c2b8',
    'output/base-scores.json':'bb7456f8bfd32a500710731c81a16036c3386470fe87067523fc77cadf75aa27',
    'output/inputs.json':'9c10e0ea7699f2c5bc76975b482f20ece1e699ed5b787cbce188882e51055ea4',
    'output/REF26.json.gz':'40d8dc6e5d08e1dbc61b930073110b2fac053157eb0472dbd49fc32e3cf33655',
    'output/Mixed25.json.gz':'863ed16d4fa6a3049ac0528e76aefbdb9dc63a2ccb59edd94aa89a07f705fb32',
    'output/Clean1400-25.json.gz':'3bfd21efa61a6d4390dda8ea13728ae3dc9da0aed6a4266fd6398fbba34ba2b4'}
PIN={
    'research/round8/box_api.py':'63d67343b94aad3a66344987b94769348ef9d381ed7ca91d49519f51f1147f27',
    'research/r44/run.py':'c65c9a19f516740de4d7c2856b13cb799dda8dc5555812060e34d2371ef44333',
    'research/r44/decoupled.py':'54654fae92d77891ba7d9f80d51d5a89e382d18b1345d0d4cac05ddc5a7798bf',
    'research/r44/decoupled_protocol.json':'81d062da81325e93e073ad78fe9c2a00a3bde69839b9c92b577d3ac052843204',
    'runs/research/r22-kiro-20261215/r22.py':'504c311eebdf382b5457b1387f3d33f57c569bb4062c7eee6789a03e2cd996db'}
R44=ROOT/'runs/research/mmd-r44/architecture-01/evidence'
R44_PIN={'report.json':'a168718a3902ba8bc1e10e589ab54b533d9edcd239edc8cd148247a9bf7f2f66',
         'pool_receipt.json':'567a50aa8122b0462d5bf28b951069ee8c87d4229309f49d0ac9436c3e110bc9',
         'oof_predictions.npz':'b87a7b0de96f00feca9f6569de2a12d7ab56576cbd07732b2de3f87e7a512804'}
# Old family blocks remain in original order; 8=LT shared trajectory, 9=IRX.
FAMILY=(0,)*12+(1,2,3,4,5,5,6,6,6,5,7,8,8,9)
ARMS=('geo_no_Y','TransferGeometry','FamilyMedoid')
SEED=20261207
LIMIT=1200

def frozen_functions(path,names,globals_):
    # Evaluate only named pure functions, never the historical Windows script or its main.
    loc=ROOT/path
    mod=ast.parse(loc.read_bytes(),filename=str(loc))
    nodes=[n for n in mod.body if isinstance(n,ast.FunctionDef) and n.name in names]
    if {n.name for n in nodes}!=set(names):raise ValueError('pinned source misses named function')
    d=dict(globals_)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(loc),'exec'),d,d)
    return [d[n] for n in names]

def baseref():
    for file,sha in BASE_PIN.items():verify(BASE/file,sha)
    z=rd(BASE/'terminal.json')
    if z['outcome']!='THREE_LOCKED_BASES_SCORED' or z['score_sha256']!=BASE_PIN['output/complete.json'] or z['variant_runs']:
        raise ValueError('base terminal identity')
    z=rd(BASE/'output/complete.json')
    if z['images']!=600 or z['stage']!='S0_ONLY' or z['test_access'] or z['weights']!=WT:
        raise ValueError('base population drift')
    return rd(BASE/'output/inputs.json'),rd(BASE/'output/base-scores.json')

def cap(t0, extra=0):
    if process_time()+extra>LIMIT-7 or monotonic()-t0+extra>1490:
        raise TimeoutError('P1 approved resource envelope: CPU/wall')

def load_heads(spec):
    import joblib
    hs=[]
    for r in spec['heads']:
        f=ROOT/r['path'];verify(f,r['sha256']);h=joblib.load(f)
        if h.n_features_in_!=32:raise ValueError('S0 head width')
        hs.append(h)
    if len(hs)!=5:raise ValueError('S0 head folds')
    return hs

def expanded_heads(spec):
    import joblib
    import numpy as np
    for name,sha in R44_PIN.items():verify(R44/name,sha)
    a=rd(R44/'report.json'); rec=rd(R44/'pool_receipt.json')
    if a['exit_code'] or a['fold_manifest']!=spec['folds'] or rec['fold_manifest_sha256']!=spec['folds']['sha256'] or rec['features_rich']!=95:
        raise ValueError('R44 old feature/fold contract')
    bb=sorted((r for r in a['model_records'] if r['path'].replace('\\','/').split('/')[-1].startswith('ExpandedQuality-')),
              key=lambda v:v['path'])
    ans=[]
    for i,r in enumerate(bb):
        f=R44/'models'/f'ExpandedQuality-{i}.joblib'
        if r['path'].replace('\\','/').split('/')[-1]!=f.name:raise ValueError('R44 old fold model order')
        verify(f,r['sha256']);h=joblib.load(f)
        if h.n_features_in_!=95:raise ValueError('R44 head width')
        ans.append(h)
    if len(ans)!=5:raise ValueError('R44 head folds')
    # Independent numeric parity on actual archived OOF inputs before touching new geometry.
    with np.load(R44/'training.npz',allow_pickle=False) as z:
        x=z['rich'];fold=z['fold']
    with np.load(R44/'oof_predictions.npz',allow_pickle=False) as z:
        y=z['ExpandedQuality']
    if len(x)!=len(y) or len(y)!=len(fold) or x.shape[1]!=95:raise ValueError('bad old OOF array shape')
    check=[]
    for i,h in enumerate(ans):
        k=np.flatnonzero(fold==i)
        if len(k)!=bb[i]['test_rows']:raise ValueError('old OOF fold row count')
        k=k[np.linspace(0,len(k)-1,128,dtype=int)]
        q=h.predict(x[k]);err=float(np.max(np.abs(q-y[k])));check.append(err)
        if err>1e-12 or not np.isfinite(q).all():raise ValueError('old ExpandedQuality OOF numeric identity')
    return ans,check

def boards(B, src, fused, members, ix, which, medoi=None):
    import numpy as np
    from ensemble_boxes.ensemble_boxes_wbf import get_weighted_box
    out=[]
    for b,cl in zip(fused,members):
        if len(cl)==1:
            out.append(b);continue
        z=np.asarray(cl)
        if which=='geo_no_Y':
            mask=np.array([ix[int(v)]>=12 for v in z[:,3]],dtype=bool)
            if not (mask.any() and (~mask).any()):
                out.append(b);continue
            x,y,u,v=get_weighted_box(z[mask], 'avg')[4:].astype('float64')
        else:
            fm=[FAMILY[i] for i in ix]
            # Named original computes also FamilyCap; keep exactly its medoid, no extra arm.
            out.append(medoi([b],[cl],fm)[1][0]);continue
        out.append(B(b.category,((x+u)/2,(y+v)/2,u-x,v-y),b.confidence))
    return out

def pred_rows(B,v):return [B(int(z[0]),tuple(z[1:5]),z[5]) for z in v]

def numerical_witnesses(pred,stems,gt,weights,groups,counts,cursor,pair):
    # Match exactly as E05. Decisions only use own image/class; global rank uses stable tie order.
    import numpy as np
    from e05_competition_eval import CLASSES, IOU_THRESHOLDS as T, iou, top_predictions
    from collections import defaultdict
    ranked=[[] for _ in CLASSES]; winners=np.zeros((sum(map(len,gt.values())),len(T)),bool)
    covered=np.zeros_like(winners)
    for i,s in enumerate(stems):
        truth=defaultdict(list)
        for j,b in enumerate(gt[s]):truth[b.category].append((cursor[i]+j,b.xyxy))
        taken=[set() for _ in T]
        if top_predictions(pred[s])!=pred[s]:raise ValueError('non-canonical arm order or illegal row')
        for b in pred[s]:
            possibilities=sorted(((j,iou(b.xyxy,z)) for j,z in truth[b.category]),key=lambda v:-v[1])
            flag=np.zeros(len(T),bool)
            for q,t in enumerate(T):
                for j,v in possibilities:
                    if v<t:break
                    covered[j,q]=True
                    if not flag[q] and j not in taken[q]:
                        flag[q]=True;taken[q].add(j);winners[j,q]=True
            ranked[b.category].append((b.confidence,i,flag))
    ap=[]
    for c,rows in enumerate(ranked):
        rows.sort(key=lambda v:-v[0])
        image=np.array([r[1] for r in rows],np.int64)
        f=np.array([r[2] for r in rows],bool).reshape(-1,len(T)).T
        matches=f.sum(1)
        a=pair(weights,weights@counts[:,c],image,np.nonzero(f)[1],np.r_[0,matches.cumsum()])
        ap.append(a)
    a=np.asarray(ap)
    agg=a.mean(0)
    return dict(ap=np.column_stack((agg.mean(1),agg)),pc=a[:,0],winners=winners,covered=covered)

def stable_sha_frozen(path, bank):
    tmp=path.with_suffix('.tmp')
    with tmp.open('xb') as f:
        with gzip.GzipFile(filename='',fileobj=f,mode='wb',mtime=0,compresslevel=3) as z:
            for s,rows in bank.items():
                z.write((json.dumps([s,[[p.category,*p.xywh,p.confidence] for p in rows]],allow_nan=False,separators=(',',':'))+'\n').encode())
        f.flush();os.fsync(f.fileno())
    tmp.replace(path);return digest(path)

def main(out, inv_path):
    import numpy as np
    import ensemble_boxes.ensemble_boxes_wbf
    from numba import njit
    from threadpoolctl import threadpool_limits
    start=monotonic()
    if str(ROOT)!=str(Path.cwd()) or os.environ.get('CUDA_VISIBLE_DEVICES')!='' or not os.environ.get('INVOCATION_ID') or out.exists():
        raise ValueError('one-time isolated systemd CPU only')
    if resource.getrlimit(resource.RLIMIT_CPU)[0]>1200:raise ValueError('CPU limit absent')
    out.mkdir(mode=0o700)
    for p,d in {**PINS,**PIN,'mmd_r38_r39_v16.json':SPEC_HASH}.items():verify(ROOT/p,d)
    sys.path.insert(0,str(ROOT))
    from e05_competition_eval import Box, IOU_THRESHOLDS, CLASSES, validation_images, score_competition
    from research.round8.box_api import trace
    from research.r44_production.fusion import make_pool, rerank_pool, pool_features
    from r9_cpu.d2_rt_duplicates_lib import nms
    from r9_cpu.util import arr, iou_matrix
    from r38_r39_credit import credit
    from r38_r39_evaluate import truth_inputs
    import r15_score as P
    inputs, official=baseref()
    spec=rd(ROOT/'mmd_r38_r39_v16.json')
    mf=ROOT/spec['manifest']['path'];verify(mf,spec['manifest']['sha256'])
    from hashlib import sha256
    ds=ROOT/'datasets/Train2000'
    ims=validation_images(mf,ds)
    if sha256(''.join(f'{q.relative_to(ds).as_posix()}\n' for q in ims).encode()).hexdigest()!=IMSHA:
        raise ValueError('H600 relative path order')
    stems=[q.stem for q in ims]
    fold_file=ROOT/spec['folds']['path'];verify(fold_file,spec['folds']['sha256'])
    groups={z['stem']:(i,str(z['scene'])) for i,f in enumerate(rd(fold_file)['folds']) for z in f}
    if len(groups)!=600 or set(groups)!=set(stems) or len({x[1] for x in groups.values()})!=364:
        raise ValueError('H600 scene/fold identity')
    ww={x['production_slot']:x['original_weight'] for x in rd(inv_path)['slots']}
    with threadpool_limits(limits=1):
        heads=load_heads(spec)
        oldglob=dict(np=np,Box=Box,arr=arr,iou_matrix=iou_matrix,credit=credit)
        sel,=frozen_functions('research/r44/decoupled.py',['select_geometry'],oldglob)
        med,xf=frozen_functions('research/r44/run.py',['balanced_geometry','extra_features'],oldglob)
        pair,=frozen_functions('runs/research/r22-kiro-20261215/r22.py',['paired'],{'np':np,'njit':njit})
        skipped={}
        try:
            qheads,parity=expanded_heads(spec)
            t=rd(ROOT/'research/r44/decoupled_protocol.json')['threshold']
            if t!=.75:raise ValueError('R44 geometry threshold drift')
        except Exception as e:
            qheads=None;parity=None;skipped['TransferGeometry']='old fold/feature compatibility: '+str(e)
        banks={};pack={}
        for k in ('full','clean'):
            pack[k]={}
            for ik,x in inputs[k].items():
                i=int(ik);path=ROOT/x['path'];key=(path,x['sha256'],x.get('selector'))
                if key not in banks:
                    cap(start);verify(path,x['sha256'])
                    if x.get('selector'):
                        raw=P.read(path)
                        for z in x['selector'].split('.'):raw=raw[z]
                        v=numeric_bank(raw.items(),stems);del raw
                    else:v=numeric_bank(stream_mapping(path),stems)
                    banks[key]=v
                pack[k][i]=banks[key]
        anchors={k:{s:pred_rows(Box,r) for s,r in stream_mapping(BASE/'output'/f'{k}.json.gz')} for k in IDS}
        if any(list(b)!=stems for b in anchors.values()):raise ValueError('archived S0 row order')
        planned=[a for a in ARMS if a not in skipped]
        preds={a:{k:{} for k in IDS} for a in planned}
        actions={a:{k:Counter() for k in IDS} for a in planned}
        t_stage=Counter();time_ref=0.;stemset=set(stems)
        for j,s in enumerate(stems,1):
            cap(start)
            h=heads[groups[s][0]]
            before=process_time()
            pt={}
            for k in pack:
                pt[k]={}
                for i,b in pack[k].items():
                    key=id(b)
                    if key not in pt:
                        raw=pred_rows(Box,b[s]); fixed=i in set(range(12))|{15,23,24}
                        per=raw if fixed else nms([q for q in raw if q.confidence>=.001],.7) if i==25 else nms(raw,.7)
                        pt[key]=(raw,per)
                    pt[k][i]=pt[key]
            t_stage['shared']+=process_time()-before
            for k,inds in IDS.items():
                before=process_time()
                bank=pt['clean' if k=='Clean1400-25' else 'full']; w=[ww[i] for i in inds]
                if not math.isclose(sum(w),WT[k],rel_tol=0.,abs_tol=1e-12):
                    raise ValueError('frozen weight identity')
                per=[bank[i][1] for i in inds];fr,cl=trace(per,w)
                c4=nms(bank[22][0],.9);best=nms(bank[21][0],.7)
                pool,ki=make_pool(fr,c4,best,sum(w),4)
                t_stage['shared']+=process_time()-before
                anchor=anchors[k][s]
                if j<=32:
                    tt=process_time()
                    if rerank_pool(pool,bank[16][1],bank[17][1],ki,h,'TransferExpanded')!=anchor:
                        raise ValueError(f'exact original S0 replay mismatch: {k} image slot {j}')
                    time_ref+=process_time()-tt
                for a in planned:
                    t0=process_time()
                    if a=='TransferGeometry' and not pool:
                        if anchor:raise ValueError('missing pool for sealed semantic anchor')
                        f=[];n=0
                    elif a=='TransferGeometry':
                        b=pool_features(pool,bank[16][1],bank[17][1],ki,'ExpandedContext')
                        enriched=np.column_stack((b,xf(pool,per,[FAMILY[i] for i in inds],bank[20][1],bank[22][1],bank[21][1]))).astype('float32')
                        if enriched.shape!=(len(pool),95) or not np.isfinite(enriched).all():
                            raise ValueError('R44 new pool 95-column contract')
                        u=qheads[groups[s][0]].predict(enriched)
                        f,n=sel(anchor,pool,u,t)
                        if len(f)!=len(anchor) or any((x.category,x.confidence)!=(y.category,y.confidence) for x,y in zip(f,anchor)):
                            raise ValueError('TransferGeometry fixed semantic identity')
                    else:
                        q=boards(Box,bank,fr,cl,inds,a,medoi=med)
                        n=sum(v.xywh!=o.xywh for v,o in zip(q,fr))
                        p,pk=make_pool(q,c4,best,sum(w),4)
                        f=rerank_pool(p,bank[16][1],bank[17][1],pk,h,'TransferExpanded')
                    preds[a][k][s]=f
                    z=actions[a][k];z['geometry_moves']+=n;z['source_clusters']+=len(fr);z['pool_rows']+=len(pool)
                    z['out_rows']+=len(f);z['changed_images']+=(f!=anchor)
                    t_stage[a]+=process_time()-t0
            if j==32:
                ## Preserve complete three-pool comparisons by removing whole arms only, never scenes.
                proj=lambda aa:process_time()+1.2*568/32*(t_stage['shared']+sum(t_stage[a] for a in aa))+42+60*len(aa)
                prior=list(planned)
                while planned and proj(planned)>=LIMIT-20:
                    a=planned.pop();skipped[a]='first32 projected complete three-pool CPU cost'
                    preds.pop(a);actions.pop(a)
                av=dict(first32_reused=True,shared_trace_cpu=t_stage['shared'],cpu_by_arm={a:t_stage[a] for a in prior},
                        baseline_exact_rows_first32=96,control_identity_cpu=time_ref,planned=planned.copy(),
                        skipped=skipped.copy(),projected_cpu_s=proj(planned))
                atomic(out/'admission.json',av)
                print('admission',av,flush=True)
                if not planned:raise TimeoutError('No whole three-pool comparison fits approved budget')
            if j%150==0:print('sealed frames in memory',j,'cpu',round(process_time(),2),flush=True)
        seals={}
        for a in planned:
            seals[a]={k:stable_sha_frozen(out/f'{a}-{k}.jsonl.gz',v) for k,v in preds[a].items()}
        atomic(out/'sealed.json',{'candidate_sha':seals,'base':BASE_PIN,'arms':planned,'no_label_decisions':True,
                                  'no_gpu':True,'head_fits':0,'test_reads':0})
        # Ground truth opens only with all admitted candidate sets sealed.
        gt,_=truth_inputs(ROOT,spec,stems)
        if list(gt)!=stems or sum(map(len,gt.values()))!=4028:
            raise ValueError('authoritative GT groups')
        sc=rd(ROOT/'runs/val/mmd-r4-claude-diagnostics/scene_lists.json')
        if set(sc['shared'])|set(sc['novel'])!=stemset or set(sc['shared'])&set(sc['novel']):raise ValueError('scene strata')
        scenes=sorted({d[1] for d in groups.values()}); lookup={g:i for i,g in enumerate(scenes)}
        gix=np.array([lookup[groups[s][1]] for s in stems])
        draws=np.random.default_rng(SEED).multinomial(len(scenes),np.full(len(scenes),1/len(scenes)),size=600)[:,gix]
        weights=np.vstack([np.ones(600,dtype=int),draws,
            *[np.array([int(groups[s][0]==i) for s in stems]) for i in range(5)],
            *[np.array([int(s in set(sc[x])) for s in stems]) for x in ('shared','novel')]])
        cnt=np.array([np.bincount([b.category for b in gt[s]],minlength=12) for s in stems])
        cursor=np.r_[0,np.cumsum(cnt.sum(1))][:-1]
        def assess(p):
            cap(start);return numerical_witnesses(p,stems,gt,weights,groups,cnt,cursor,pair)
        def view(d):
            return dict(delta_pp=d[0].tolist(),ci95_pp=np.quantile(d[1:601],[.025,.975],axis=0).tolist(),
                        five_folds_pp=d[601:606].tolist(),shared_novel_pp=d[606:608].tolist())
        rr={};values={}
        for k,anchor in anchors.items():
            ref=assess(anchor)
            ob=np.asarray([list(official[k]['full']['per_class'][c]['by_iou'].values()) for c in CLASSES])*100
            if not np.allclose(ref['pc'],ob,atol=1e-9,rtol=0):raise ValueError('sealed nominal AP parity')
            for j,g in enumerate(('shared','novel'),606):
                o=np.asarray(list(official[k][g]['by_iou'].values()))*100
                if not np.allclose(ref['ap'][j,1:],o,atol=1e-9,rtol=0):raise ValueError('sealed nominal stratum AP parity')
            rr[k]={}
            for a in planned:
                m=assess(preds[a][k]);d=m['ap']-ref['ap'];values[a,k]=d
                exact=score_competition(gt,preds[a][k])
                verified=np.asarray([list(exact['per_class'][c]['by_iou'].values()) for c in CLASSES])*100
                if not np.allclose(verified,m['pc'],atol=1e-9,rtol=0):raise ValueError('variant official scorer parity')
                hit=(m['winners']&~ref['winners']).sum(0);loss=(ref['winners']&~m['winners']).sum(0)
                rr[k][a]=dict(**view(d),absolute_ap_pct=m['ap'][0].tolist(),
                    class_delta_pp={c:d1.tolist() for c,d1 in zip(CLASSES,m['pc']-ref['pc'])},
                    coverage_new=(m['covered']&~ref['covered']).sum(0).tolist(),
                    coverage_lost=(ref['covered']&~m['covered']).sum(0).tolist(),
                    matched_new=hit.tolist(),matched_lost=loss.tolist(),actions=dict(actions[a][k]))
            atomic(out/f'{k}-results.json',rr[k]);print('official results',k,rr[k].keys(),'cpu',round(process_time(),2),flush=True)
        dd={a:{'clean_minus_mixed':view(values[a,'Clean1400-25']-values[a,'Mixed25']),
               'mixed_minus_ref':view(values[a,'Mixed25']-values[a,'REF26'])} for a in planned}
        atomic(out/'complete.json',dict(outcome='COMPLETE' if len(planned)==3 else 'PARTIAL_BY_FROZEN_BUDGET_OR_IDENTITY',
            cpu_s=process_time(),wall_s=monotonic()-start,active_arms=planned,omitted=skipped,score_pools=rr,
            differences=dd,seals=seals,strict_thresholds=list(IOU_THRESHOLDS),mAP_first=True,
            baseline_prediction_rescores=0,labels_scope='H600 scoring only',seed=SEED,
            datasets=600,scenes=364,draws=600,scope='strict archived roles / three common S0 / no SAM',quality_parity=parity,
            gpu=False,fits=0,production=False,test_reads=0))

if __name__=='__main__':
    if len(sys.argv)!=3:raise SystemExit('output inventory')
    out=Path(sys.argv[1])
    try:
        main(out,Path(sys.argv[2]))
    except Exception as e:
        if out.is_dir() and not (out/'terminal.json').exists():
            atomic(out/'terminal.json',dict(outcome='ENGINEERING_STOP',detail=str(e),
                   error_type=type(e).__name__,gpu=False,test_reads=0,process_core_s=process_time()))
        raise
    else:atomic(out/'terminal.json',dict(outcome=rd(out/'complete.json')['outcome'],complete_sha256=digest(out/'complete.json')))
