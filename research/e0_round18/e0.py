"""Frozen Round 18 E0. H600-only oracle diagnosis; never export perturbed predictions."""
import os, sys, time, gc, json, resource
from pathlib import Path
from collections import Counter
from importlib.metadata import version
from dataclasses import replace

START = time.monotonic()
os.environ['CUDA_VISIBLE_DEVICES'] = ''
for k in ('OMP','MKL','OPENBLAS','NUMEXPR','NUMBA'):
    os.environ[k+'_NUM_THREADS']='1'
root=Path.cwd()
out=Path(__file__).resolve().parent
historical=root/'runs/ops/ecdet-closeout-fusion-20261210/results'
sys.path[:0]=[str(root), str(root/'runs/ops/spatial-edge-20261207/inputs/source')]
import joblib, numpy as np
import ensemble_boxes.ensemble_boxes_wbf as W
import r15_score as P
import r38_r39_evaluate as E
from research.r45 import evaluate as Ev
from research import rpsb_final60_pool as C
from research.r44_production import fusion as F
from r9_cpu.d2_rt_duplicates_lib import nms
from postproc_eval import CUTOFF, submit
from e05_competition_eval import Box, iou, top_predictions
from dfine_bootstrap import Prepared

pools={'P2E2':'V38-dual22-control-ECDet2','P13E2':'V38-dual44-control-ECDet2'}
arms=['REF','O4','P2_eta','O1_10','O1_25','O3','O5','O2_eta']
TH=[.5,.75,.9,.95]
ETA=.05

def setup():
    # Same V38 setup as 6941e957 fixed_pool.py. Reuse original ECDet cache, not the IRX replacement.
    global stems,gt,ec,old,shared,rng_z,draws,q90,median,manifest
    spec=P.read(root/'mmd_r38_r39_v16.json')
    R,_=Ev.frozen_assets(root)
    plan=P.read(historical/'plan.json')
    assert C.sha(historical/'plan.json')=='b3f1e2c04ea9a7668568f0d4c044a409b55fb6c191d7f91ec69fadd4760fd16c'
    assert C.sha(historical/'summary.json')=='bb2aeeebcc23d47e8340f55213829afd39ac2ad9c9f8ffa76da5bbeebae19b5a'
    old=P.read(historical/'summary.json')
    mf=root/'runs/ops/rpsb-final60-pool-20261208/attempt-06/results/manifest.json'
    assert C.sha(mf)==plan['old_manifest_sha256']
    inputs=P.read(mf)['inputs']
    for name,h in plan['source_sha256'].items():
        assert C.sha(root/name)==h,name
    assert {k:version(k) for k in plan['environment']}==plan['environment']
    stems=[p.stem for p in Ev.validation_images(Ev.checked(root,spec['manifest']),root)]
    gt,_=E.truth_inputs(root,spec,stems)
    assert len(stems)==len(set(stems))==600 and sum(map(len,gt.values()))==4028
    folds=P.read(Ev.checked(root,spec['folds']))['folds']
    fold={r['stem']:i for i,f in enumerate(folds) for r in f}
    scene={r['stem']:r['scene'] for f in folds for r in f}
    scenes=sorted(set(scene.values()))
    sid=np.array([scenes.index(scene[s]) for s in stems])
    draws=np.random.default_rng(20261207).multinomial(len(scenes),np.full(len(scenes),1/len(scenes)),size=600)[:,sid]
    groups=root/'runs/val/mmd-r4a-scene-reviewed.json'
    scene4=P.read(groups)['scene_groups']
    train=root/'.e02-split/multimodal_train_70.txt'
    t={Path(x).stem for x in train.read_text(encoding='utf-8-sig').splitlines() if x}
    seen={scene4[s] for s in t}
    shared={s for s in stems if scene4[s] in seen}
    assert len(t)==1400 and t.isdisjoint(stems) and len(shared)==455
    rng=np.random.default_rng(20261218)
    rng_z={s:rng.standard_normal((len(gt[s]),4)) for s in stems}
    ep=root/'runs/research/ecdet_x_migration_20261209/formal-final-20261209a/final_export/final_ema_h600_raw_top300.json'
    assert C.sha(ep)==plan['ecdet_raw_sha256']
    raw=E.unpack(P.read(ep)['rows'])
    assert set(raw)==set(stems)
    ec={s:nms([b for b in raw[s] if b.confidence>=.001],.7) for s in stems}
    del raw
    median,q90=np.quantile([b.confidence for s in stems for b in ec[s]],[.5,.9]).tolist()
    # Native export used torchvision.batched_nms float32, not fixed_pool's NumPy NMS.
    # Audit the two contracts. The single reference for κ must be the member actually sent to WBF.
    ne=ep.parent/'final_ema_h600_nms70_top100.json'
    assert C.sha(ne)==plan['ecdet_nms_sha256']
    native=E.unpack(P.read(ne)['rows'])
    native_score=scores(native)
    compare=Counter()
    for s in stems:
        local=top_predictions(ec[s])
        compare['different_order_or_rows_images']+=int(local!=native[s])
        compare['different_set_images']+=int(set(local)!=set(native[s]))
        compare['only_fixed_pool_rows']+=len(set(local)-set(native[s]))
        compare['only_native_rows']+=len(set(native[s])-set(local))
    audit=dict(native_pct=native_score,native_sha=plan['ecdet_nms_sha256'],top100=compare)
    del native
    streams=[(r['name'],Ev.load_bank(root,r,stems),float(r['weight'])) for r in Ev.source_records(root,spec)[0]]
    ctx,method=C.CTX['V38']; cfg=R['contexts'][ctx]
    for n,w in cfg['additions'].items():
        bank=Ev.load_bank(root,inputs[n],stems)
        streams.append((n,{s:nms(bank[s],cfg['c4_nms'] if n=='C4' else .7) for s in stems},float(w)))
        if n=='C4': c4={s:nms(bank[s],.9) for s in stems}
        if n=='Best': best=streams[-1][1]
        del bank
    cand={'ECDet':ec}
    for n in ('R45Final','R45Best'):
        p=root/f'runs/ops/r45-joint-production-20261207/attempt-02/results/prepared/{n}-nms70.json.gz'
        assert C.sha(p)==inputs[n]['cache_sha256']
        cand[n]=E.unpack(P.read(p))
    names=[x[0] for x in streams]
    C.STATE.update(streams=streams,candidates=cand,best_weight=cfg['best_weight'],method=method,
                   heads=[joblib.load(Ev.checked(root,r)) for r in spec['heads']],fold=fold,
                   r6=names.index('R6'),r7=names.index('R7'),c4=c4,best=best)
    manifest=dict(freeze_commit='61c518bbc9614a0bc990c611487a5ffc0122c628',protocol_sha=C.sha(out/'protocol.md'),
      script_sha=C.sha(Path(__file__)),scorer_bootstrap_sha=C.sha(root/'runs/ops/spatial-edge-20261207/inputs/source/dfine_bootstrap.py'),
      environment=plan['environment'],replay_sources=plan['source_sha256'],truth=spec['truth'],folds=spec['folds'],
      reviewed_scenes_sha=C.sha(groups),train_manifest_sha=C.sha(train),n_scene=len(scenes),n_shared=len(shared),
      n_gt=4028,ecdet_raw_sha=C.sha(ep),streams={n:w for n,_,w in streams},n_member_rows=sum(map(len,ec.values())),
      q90=q90,median=median,member_control_audit=audit,oracle=True,gpu=0,training=False,production=False,bootstrap_seed=20261207,draws=600,
      setup_seconds=time.monotonic()-START)
    C.write(out/'inputs.json',manifest)
    print('ready',manifest['n_member_rows'],q90,median,flush=True)

def match(s,rows,t=.5):
    # Stable greedy one-to-one, equal-IoU ties follow original label order, no implicit Top100 here.
    used={}
    for i in sorted(range(len(rows)),key=lambda i:-rows[i].confidence):
        b=rows[i]
        v,j=max(((iou(b.xyxy,y.xyxy),-j) for j,y in enumerate(gt[s])
                 if j not in used and y.category==b.category),default=(-1,None))
        if v>=t: used[-j]=i
    return used

def as_box(b,z):
    x,y,X,Y=map(float,z)
    return Box(b.category,((x+X)/2,(y+Y)/2,X-x,Y-y),b.confidence)

def perturb(b,F,x):
    """F has xyxy coordinates; largest segment fraction with IoU>=.80, image clipping."""
    a=np.asarray(b.xyxy)
    def point(t): return np.clip(a+t*x,0.,1.)
    def ok(t):
        z=point(t)
        return z[2]>z[0] and z[3]>z[1] and iou(z,F)>=.8
    if ok(1):return as_box(b,point(1)),1.
    lo,hi=0.,1.
    if not ok(0):
        # Also check for interior feasibility if both endpoints fail:
        # clipping/contact breakpoints make intersection−.8*union piecewise quadratic.
        knots={0.,1.}
        for i in range(4):
            if x[i]:
                for v in (0.,1.,F[i%2],F[i%2+2]):
                    t=(v-a[i])/x[i]
                    if 0<t<1:knots.add(t)
        def margin(t):
            p=point(t)
            ia=np.maximum(np.minimum(p[2:],F[2:])-np.maximum(p[:2],F[:2]),0).prod()
            return 1.8*ia-.8*((p[2:]-p[:2]).prod()+(F[2:]-F[:2]).prod())
        knots=sorted(knots)
        for l,u in reversed(list(zip(knots,knots[1:]))):
            m=(l+u)/2
            v0,v1,v2=margin(l),margin(m),margin(u)
            den=v0+v2-2*v1
            t=m+(u-l)*(v0-v2)/(4*den) if den<0 else m
            candidates=[k for k in (l,m,t,u) if l<=k<=u and ok(k)]
            if candidates:
                lo,hi=max(candidates),u
                break
        else:return b,0.
    for _ in range(25):
        mid=(lo+hi)/2
        if ok(mid):lo=mid
        else:hi=mid
    return as_box(b,point(lo)),lo

def weight_box(row):
    return as_box(Box(int(row[0]),(0,0,0,0),min(float(row[1]),1.)),row[4:])

def traced(s,job,rows):
    # Native WBF primitives, following P1 trace (6f977d1), with membership of the last stream.
    st=C.STATE
    per=[bank[s] for _,bank,_ in st['streams']]+[st['candidates'][n][s] for n,_ in job['r45']]+[rows]
    ww=np.array([w for _,_,w in st['streams']]+[w for _,w in job['r45']]+[2.])
    corners=[[[max(0.,min(1.,v)) for v in b.xyxy] for b in bs] for bs in per]
    filtered=W.prefilter_boxes(corners,[[b.confidence for b in r] for r in per],
                               [[b.category for b in r] for r in per],ww,.001)
    clusters=[]; fused_rows=[]
    for rs in filtered.values():
        members=[]; weighted=np.empty((0,8))
        for r in rs:
            j,_=W.find_matching_box_fast(weighted,r,.75)
            if j<0:
                members.append([r.copy()]);weighted=np.vstack((weighted,r.copy()))
            else:
                members[j].append(r);weighted[j]=W.get_weighted_box(members[j],'avg')
        for j,c in enumerate(members):
            weighted[j,1]=weighted[j,1]*min(len(ww),len(c))/ww.sum()
        fused_rows.extend(weighted);clusters.extend(members)
    order=np.asarray(fused_rows)[:,1].argsort()[::-1]
    fused=[weight_box(fused_rows[j]) for j in order]
    owners={}
    for b,j in zip(fused,order):
        for r in clusters[j]:
            if int(r[3])==len(per)-1:
                owners[(int(r[0]),tuple(r[4:]))]=(b,len(clusters[j]),float(r[1]/sum(z[1] for z in clusters[j])))
    pool,kinds=F.make_pool(fused,st['c4'][s],st['best'][s],sum(list(ww)),st['best_weight'])
    x=F.pool_features(pool,per[st['r6']],per[st['r7']],kinds,st['method'])
    utility=st['heads'][st['fold'][s]].predict(x)
    ranked=[replace(b,confidence=float(np.sqrt(b.confidence*np.clip(v,.001,1)))) for b,v in zip(pool,utility)]
    suppressed=nms(ranked,.9); final=submit(suppressed,0)
    rank={id(r):j for j,r in enumerate(sorted(ranked,key=lambda b:-b.confidence))}
    inside={id(p):(i,r) for i,(p,r) in enumerate(zip(pool,ranked))}
    kept={id(b) for b in suppressed}
    top={id(b):i for i,b in enumerate(final)}
    result={}
    for i,b in enumerate(rows):
        key=(b.category,tuple(corners[-1][i]))
        if key not in owners:continue
        z,count,share=owners[key]
        rec=result[i]=dict(box=z,support=count,weight=share)
        if id(z) in inside:
            pre,r=inside[id(z)]
            rec.update(pre=pre,rank=rank[id(r)],nms=id(r) in kept,cut=r.confidence>CUTOFF,top=top.get(id(r)))
    return final,result,per[:-1]+[st['c4'][s],st['best'][s]]

def account(s,rows,g,i,t,trace,final,m,c):
    c['opportunities']+=1
    c['any_final_match']+=int(g in m)
    if i not in trace: c['wbf_input_loss']+=1;return
    d=trace[i]
    c['single_source']+=int(d['support']==1)
    c['sum_actual_coord_share']+=d['weight']
    if iou(d['box'].xyxy,gt[s][g].xyxy)<t:
        c['wbf_coordinate_loss']+=1;return
    c['wbf_hit']+=1
    if 'pre' not in d:
        c['cut_or_pre200_or_dedup_loss']+=1;return
    c['expanded_hit']+=1
    c['pre_rank_lt100']+=int(d['pre']<100)
    c['reweighted_rank_lt100']+=int(d['rank']<100)
    c['rerank_exit100']+=int(d['rank']>=100>d['pre'])
    c['rerank_enter100']+=int(d['pre']>=100>d['rank'])
    if not d['nms']:c['nms90_loss']+=1;return
    if not d['cut']:c['cut_loss']+=1;return
    if d['top'] is None:c['top100_loss']+=1;return
    c['same_cluster_geometric_final']+=1
    if m.get(g)==d['top']:c['same_cluster_tp']+=1
    else:c['assignment_loss']+=1

def summarize(v):
    x=np.asarray(v)
    return dict(n=len(x),mean=float(x.mean()),p50=float(np.median(x)),p90=float(np.quantile(x,.90)),
                rms=float(np.sqrt((x*x).mean()))) if len(x) else dict(n=0)

def scores(pred):
    m=E.metrics(gt,pred)
    return [100*m['mAP50-95']]+[100*v for v in m['by_iou'].values()]

def pool_scores(pred):
    a=Prepared(pred,gt,stems)
    point=scores(pred)
    def statistic(d):
        x=a.evaluate(d)*100
        return np.r_[x.mean(),x]
    assert np.max(np.abs(point-statistic(np.ones(len(stems),dtype=int))))<1e-7
    mask=np.array([int(s in shared) for s in stems])
    return dict(all=point,new=statistic(1-mask).tolist(),shared=statistic(mask).tolist()),np.array([statistic(d) for d in draws])

def run(pool):
    start=time.monotonic()
    job=old[pools[pool]]['job']
    assert job['family']==[['ECDet',2.]] and not job['replace_c3'] and job['tau']==.001
    refpath=historical/pools[pool]/'predictions.json.gz'
    assert C.sha(refpath)==old[pools[pool]]['prediction_sha256']
    saved=E.unpack(P.read(refpath))
    alpha=2./old[pools[pool]]['wbf_total_weight']
    assert abs(sum(manifest['streams'].values())+sum(w for _,w in job['r45'])+2-2/alpha)<1e-9
    receipt=dict(job=job,ref_sha=C.sha(refpath),alpha=alpha,
                 order=['mAP']+[f'AP{i}' for i in range(50,100,5)],arms={})
    unique={str(t):Counter() for t in TH}
    before=Counter();after=Counter()
    ref={}; direct={};o4={};pairs=[];em={};fm={}; maxerr=0.
    resume=os.getenv('E0_PRIOR_TRACE')
    if resume:
        prior=P.read(Path(resume)/f'{pool}-trace.json')
        assert prior['ref_sha']==receipt['ref_sha'] and prior['ref_max_row_error']==0 and prior['job']==job
        assert P.read(Path(resume)/'inputs.json')['protocol_sha']==manifest['protocol_sha']
        unique=prior['trace'];before=prior['o4_before'];after=prior['o4_after']
    for si,s in enumerate(stems):
        r=ec[s]
        if resume:
            f=saved[s]; ref[s]=f; direct[s]=f.copy()
            em[s]=match(s,r);fm[s]=match(s,f)
            missed={em[s][g] for g in em[s].keys()-fm[s].keys()}
            o4[s]=[replace(b,confidence=max(b.confidence,q90)) if i in missed else b for i,b in enumerate(r)]
            if o4[s]==r:o4_final[s]=f
            else:
                C.STATE['candidates']['ECDet']=o4
                o4_final[s]=C.predict((s,job))[1]
            for g in sorted(em[s].keys() & fm[s].keys()):
                i=em[s][g];j=fm[s][g]
                y=gt[s][g];L=np.array(y.xywh[2:]*2);Fxy=np.asarray(f[j].xyxy)
                pairs.append((s,g,i,j,L,Fxy,(Fxy-y.xyxy)/L,rng_z[s][g],False))
            continue
        f,tr,others=traced(s,job,r)
        assert len(f)==len(saved[s]) and all(b.category==c.category for b,c in zip(f,saved[s])),s
        for b,c in zip(f,saved[s]):
            maxerr=max(maxerr,abs(b.confidence-c.confidence),*(abs(x-y) for x,y in zip(b.xywh,c.xywh)))
        assert maxerr<1e-7,(s,maxerr)
        ref[s]=f; direct[s]=f.copy()
        other=E.quality(gt[s],[b for z in others for b in z if b.confidence>=.001])
        for t in TH:
            a=match(s,r,t); m=match(s,f,t)
            for g,i in a.items():
                if other[g]<t:account(s,r,g,i,t,tr,f,m,unique[str(t)])
            if t==.5:em[s]=a;fm[s]=m
        missing=em[s].keys()-fm[s].keys()
        promoted=[replace(b,confidence=max(b.confidence,q90)) if i in {em[s][g] for g in missing} else b for i,b in enumerate(r)]
        o4[s]=promoted
        if promoted==r: newf,newtr=f,tr
        else:newf,newtr,_=traced(s,job,promoted)
        newm=match(s,newf)
        for g in missing:
            i=em[s][g]
            account(s,r,g,i,.5,tr,f,fm[s],before)
            account(s,promoted,g,i,.5,newtr,newf,newm,after)
            after['promoted']+=int(promoted[i]!=r[i])
        after['additional_other_gt']+=len(newm.keys()-fm[s].keys()-missing)
        after['lost_ref_gt']+=len(fm[s].keys()-newm.keys())
        o4_final[s]=newf
        for g in sorted(em[s].keys() & fm[s].keys()):
            i=em[s][g];j=fm[s][g]
            y=gt[s][g];L=np.array(y.xywh[2:]*2)
            Fxy=np.asarray(f[j].xyxy)
            pairs.append((s,g,i,j,L,Fxy,(Fxy-y.xyxy)/L,rng_z[s][g],tr.get(i,{}).get('top')==j))
        if (si+1)%200==0: print(pool,'trace',si+1,round(time.monotonic()-start),flush=True)
    sigma=np.std([p[6] for p in pairs],axis=0)
    o2={s:ec[s].copy() for s in stems}
    dose=Counter()
    h=[]; moves=[]; fractions=[]
    for s,g,i,j,L,Fxy,r,z,ident in pairs:
        req=ETA*r+np.sqrt(ETA*(1-ETA))*sigma*z
        b=ec[s][i];F0=ref[s][j]
        target=Fxy-req*L
        direct[s][j]=as_box(F0,np.clip(target,0,1))
        b2,frac=perturb(b,Fxy,-req*L/alpha)
        o2[s][i]=b2
        fractions.append(frac)
        dose['already_below_80']+=int(iou(b.xyxy,Fxy)<.80)
        dose['same_source_cluster_tp']+=int(ident)
        dose['unchanged_infeasible']+=int(frac==0)
        dose['shortened_nonzero']+=int(0<frac<1)
        dose['full_fraction']+=int(frac==1)
        dose['member_image_clip']+=int(np.any(np.abs(np.asarray(b.xyxy)-frac*req*L/alpha-b2.xyxy)>1e-10))
        dose['direct_image_clip']+=int(np.any(np.abs(target-direct[s][j].xyxy)>1e-10))
        h.append(req);moves.append((np.asarray(b.xyxy)-b2.xyxy)/L)
    residual=np.array([p[6] for p in pairs]);h=np.array(h);moves=np.array(moves)
    actual=np.array([(xy-direct[s][j].xyxy)/L for s,g,i,j,L,xy,*_ in pairs])
    def R2(hat):
        return float(1-((residual-hat)**2).sum()/((residual-residual.mean(0))**2).sum())
    receipt.update(ref_max_row_error=maxerr,trace=unique,o4_before=before,o4_after=after,
      dose=dict(counts=dose,pairs=len(pairs),sigma=sigma.tolist(),fraction=summarize(fractions),
                requested=summarize(h),member=summarize(moves),direct=summarize(actual),
                nominal=summarize(moves*alpha),R2_requested=R2(h),R2_direct=R2(actual),
                R2_nominal=R2(moves*alpha),n_ref_matched=sum(map(len,fm.values())),
                n_member_matched=sum(map(len,em.values()))))
    if resume:
        receipt['dose']['counts']['same_source_cluster_tp']=prior['dose']['counts']['same_source_cluster_tp']
        assert receipt['dose']==prior['dose']
        receipt['trace_reused']=C.sha(Path(resume)/f'{pool}-trace.json')
    C.write(out/f'{pool}-trace.json',receipt)
    for arm in arms:
        tick=time.monotonic()
        candidate={};pred={}; changed=Counter(); move=[]
        for s in stems:
            rows=ec[s];mi={i:g for g,i in em[s].items()}
            if arm=='O4':new=o4[s]
            elif arm=='O2_eta':new=o2[s]
            elif arm in ['REF','P2_eta']:new=rows
            else:
                new=[]
                for i,b in enumerate(rows):
                    if arm.startswith('O1') and i in mi:
                        a=np.asarray(b.xyxy)
                        b=as_box(b,a+int(arm[-2:])/100*(np.asarray(gt[s][mi[i]].xyxy)-a))
                    elif arm=='O3' and i in mi:b=replace(b,confidence=max(q90,b.confidence))
                    elif arm=='O5' and i not in mi and b.confidence>median:b=replace(b,confidence=.1*b.confidence)
                    new.append(b)
            changed['member_rows_changed']+=sum(b!=z for b,z in zip(rows,new))
            candidate[s]=[b for b in new if b.confidence>=.001]
            changed['below_cut']+=len(rows)-len(candidate[s])
            if arm=='P2_eta':pred[s]=direct[s]
            elif arm=='O4':pred[s]=o4_final[s]
            elif candidate[s]==rows:pred[s]=ref[s]
            else:
                C.STATE['candidates']['ECDet']=candidate
                pred[s]=C.predict((s,job))[1]
            if arm in ['O2_eta','P2_eta']:
                m=match(s,pred[s])
                for g in fm[s].keys() & em[s].keys():
                    if g not in m:changed['paired_lost']+=1;continue
                    i,j=fm[s][g],m[g]
                    changed['rematched_same_gt']+=1
                    x=ref[s][i];y=pred[s][j]
                    changed['rank_changed']+=int(i!=j)
                    changed['score_changed']+=int(x.confidence!=y.confidence)
                    move.append((np.array(x.xyxy)-y.xyxy)/np.array(gt[s][g].xywh[2:]*2))
        single=scores(candidate) if arm!='P2_eta' else baseline
        metrics,dist=pool_scores(pred)
        if arm=='REF':
            baseline=single;anchor=metrics;refdraw=dist
            assert abs(manifest["member_control_audit"]["native_pct"][0]-56.65179608184597)<1e-5,manifest["member_control_audit"]
            assert abs(metrics['all'][0]-100*old[pools[pool]]['metrics']['mAP50-95'])<1e-7
        delta={k:(np.array(v)-anchor[k]).tolist() for k,v in metrics.items()}
        ds=(np.array(single)-baseline).tolist()
        ci=np.percentile(dist-refdraw,[2.5,97.5],axis=0).T
        result=dict(single_pct=single,single_delta_pp=ds,pool_pct=metrics,pool_delta_pp=delta,
                    paired_ci95_pp=ci.tolist(),changed=changed,seconds=time.monotonic()-tick)
        if arm in ['O1_10','O1_25','O3','O5']:
            result['kappa']=delta['all'][0]/ds[0] if ds[0] else None
        if move:result['actual_final_same_gt']=summarize(move)
        receipt['arms'][arm]=result
        receipt['wall_s_since_setup']=time.monotonic()-start
        receipt['peak_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        C.write(out/(pool+'.json'),receipt)
        print(pool,arm,'single and pool pp',ds[0],delta['all'][0], 'elapsed',round(time.monotonic()-START,2),flush=True)
        del pred,candidate,dist
    receipt['complete']=True
    C.write(out/(pool+'.json'),receipt)

if __name__=='__main__':
    setup()
    o4_final={}
    gc.collect();gc.freeze()
    from multiprocessing import get_context
    child=get_context('fork').Process(target=run,args=('P2E2',));child.start()
    try:run('P13E2')
    finally:child.join()
    assert child.exitcode==0,child.exitcode
    usage=[resource.getrusage(w) for w in (resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN)]
    C.write(out/'complete.json',dict(exit_code=0,wall_s=time.monotonic()-START,
       cpu_s=sum(u.ru_utime+u.ru_stime for u in usage),max_individual_rss_kib=max(u.ru_maxrss for u in usage),
       physical_GPU_use=0,child_exit=child.exitcode))
