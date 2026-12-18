"""One authorized finite vote/geometry trial. No inference, GPU, SAM or Test1000."""
from collections import Counter
import gc,json,math,os,pickle,sys,time
from hashlib import sha256
from pathlib import Path

ROOT=Path.cwd()
CODE=Path(__file__).resolve().parent
OUT=Path(os.environ['JOINT_RUN']).resolve()
FROZEN='0913c41dbc7d34d5af04dd8e0ba29e33e12e701e'
CORE=ROOT/'runs/research/mature-replay-20261217a/joint/core.py'
CORE_SHA='59890746152df9d25786f367b4cd44c51ad08b572ca02e684729448d17a5ebea'
PLAN_SHA='410315ddf568525fcd3260b24e59033b3f18008fff1b30a94b8418bba379df0d'
ALGO_SHA='899655982e69d781573a23f403bc4f2a8b0abce5dc9d5d8c4ca53128f1d78d5f'
TRUTH_SHA='3594c504c0e639baf0ffa68aa3a1f0462392aa50733d4341759e8c129a2cc42d'
FOLDS_SHA='b05532eab1779ced64328d93be1d1024fae4b9011a5d1b438b549a51e05d9e5f'
OLD=ROOT/'runs/research/mature-vote-geometry-20261218b'
OLD_RESULT='a228af17db70b7d85d6a4d0ec8fabbe9dbea50d4373a5022a7e67a085a540f68'
OLD_SCORE={
 ('discovery','P2E2'):'fc68db865068e7610ab4f3380a2c54e2528580dc68d03963674ea4ff8d497e24',
 ('discovery','P13E2'):'3a9a82cfacf9f2a97cde94dce41ab454176bf6b33302bdff6f3cea053022b9c9',
 ('reserve','P2E2'):'c5c4483afa47124b65ea693c32c13ca98f11d444fc1c0d57632a71deb4766ce4',
 ('reserve','P13E2'):'687a3a90dec1c394eeaf92d5c94f5ffb8efa15da06ab83e10fc9dd1f5c3b9e2e',
}
POOLS=('P2E2','P13E2')
GEOM=('SHARED-HALF','MASS-CAP')
MS=('mAP50-95','AP50','AP75','AP90','AP95'); IX=[0,1,6,9,10]
CG=Path('/sys/fs/cgroup')/Path('/proc/self/cgroup').read_text().strip().split('::')[-1].lstrip('/')
START=time.monotonic()
MAXCPU=2100.; MAXDISK=int(.8*2**30)

def digest(p):
    h=sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()

def check(p,h):
    if digest(p)!=h:raise ValueError(f'frozen asset hash mismatch: {p.name}')
    return p

def put(name,obj):
    p=OUT/name; t=p.with_suffix(p.suffix+'.tmp')
    with t.open('x') as f:json.dump(obj,f,indent=2,allow_nan=False,default=lambda z:z.tolist());f.write('\n')
    if p.exists():raise IOError(f'archive already exists: {name}')
    t.rename(p)
    return dict(file=p.name,sha256=digest(p))

def cpu():
    return int(dict(s.split() for s in (CG/'cpu.stat').read_text().splitlines())['usage_usec'])/1e6

def resources():
    c=cpu()
    if c>=MAXCPU-8:raise RuntimeError(('CPU hard cap',c))
    mem=int(next(r.split()[1] for r in Path('/proc/meminfo').read_text().splitlines() if r.startswith('MemAvailable:')))
    if mem<3*1024**2:raise RuntimeError(('memory coexistence pressure KiB',mem))
    n=sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file())
    if n>=MAXDISK:raise RuntimeError(('disk hard cap',n))
    for tag in ('memory','io'):
        def rate():return float(Path('/proc/pressure',tag).read_text().splitlines()[1].split()[1].split('=')[1])
        if rate()>2.:
            time.sleep(1.0)
            if rate()>2.:raise RuntimeError(('sustained resource interference',tag,rate()))
    return c

def load_json(file):
    return json.loads(file.read_text())

def cohort(c,stems,scene,count_scenes):
    sys.path.insert(0,str(c.R/'ap-preservation-a-20261216a'))
    import numpy as np
    import assess as S
    S.ledger.Counter=Counter
    rec=c.spec['truth']
    assert rec['sha256']==TRUTH_SHA and rec.get('selector')=='truth'
    raw=c.P.read(c.Ev.checked(ROOT,rec))
    for name in rec.get('selector','').split('.'):
        if name:raw=raw[name]
    if set(raw)!=set(c.stems) or sum(map(len,raw.values()))!=4028:raise ValueError('legacy H600 GT identity')
    gt=c.E.unpack({s:raw[s] for s in stems}); del raw
    names=sorted({scene[s] for s in stems})
    if len(names)!=count_scenes:raise ValueError('frozen actual scene count differs')
    si={x:i for i,x in enumerate(names)}
    ids=np.asarray([si[scene[s]] for s in stems])
    draw=np.random.default_rng(20261207).multinomial(len(names),np.full(len(names),1/len(names)),size=600)[:,ids]
    ws=np.vstack([np.ones(len(stems),dtype=int),draw,*[np.asarray([int(c.fold[s]==k) for s in stems]) for k in range(5)]])
    count=np.asarray([np.bincount([t.category for t in gt[s]],minlength=12) for s in stems])
    keys={(s,j):i for i,(s,j) in enumerate((s,j) for s in stems for j in range(len(gt[s])))}
    return S,gt,ws,count,keys,dict(images=len(stems),scenes=len(names),gt_12=count.sum(0),gt_sha256=TRUTH_SHA,
                                   original_folds_images=ws[601:].sum(1))

def old_reference(stage,pool,stems,published):
    import numpy as np
    npz=check(OLD/f'{stage}-{pool}-score.npz',OLD_SCORE[stage,pool])
    q=published[stage]['scores'][pool]
    with np.load(npz,allow_pickle=False) as st:
        if list(st['stems'])!=list(stems):raise ValueError('old scene/order is not exact')
        bank={}
        for a in ('REF','W-LT'):
            bank[a]={k:st[a+'_'+k] for k in ('ap','winners','lengths')}
            bank[a]['per_class']=np.asarray(q[a]['class_metrics'])
            if abs(bank[a]['ap'][0,0]-q[a]['metrics_pct']['mAP50-95'])>1e-11:
                raise ValueError('old scorer array/aggregate differs')
    return bank

def pkl_save(label,p,stems,arms,stats,events):
    dst=OUT/f'{label}-{p}.pkl'
    if any(set(frames)!=set(stems) for frames in arms.values()):
        raise ValueError('incomplete predictions')
    with dst.open('xb') as f:pickle.dump({k:{s:b[s] for s in stems} for k,b in arms.items()},f,protocol=5)
    geo=put(f'{label}-{p}-geometry.json',dict(summary=stats,events=events))
    resources()
    return dict(file=dst.name,sha256=digest(dst),geo=geo,geometry_trigger=stats,rows=len(stems))

def pkl_load(asset,stems):
    with check(OUT/asset['file'],asset['sha256']).open('rb') as f:bank=pickle.load(f)
    if any(list(r)!=list(stems) for r in bank.values()):raise ValueError('sealed stem order differs')
    return bank

def score(c,stage,stems,scene,n,asset,published):
    import numpy as np
    S,gt,ws,count,keys,meta=cohort(c,stems,scene,n)
    answers={}; score_calls=0
    for p,a in asset.items():
        pr=pkl_load(a,stems)
        if any(pr['REF'][s]!=c.refs[p][s] for s in stems):
            raise ValueError('REF in sealed score input differs from locked original')
        archive={} if stage=='pilot' else old_reference(stage,p,stems,published)
        res=dict(archive)
        for k,v in pr.items():
            resources()
            if k in res:continue
            dupe=next((g for g in pr if g in res and pr[g]==v),None)
            if dupe is not None:res[k]=res[dupe]
            else:
                res[k]=S.assess_arm(v,gt,stems,ws,count,keys,None,f'{stage}-{p}-{k}')
                score_calls+=1
        answers[p]={}
        for k,z in res.items():
            other=('REF','W-LT','W','G','J_BLIND') if k=='J' else ('REF',)
            effect={}
            for ref in other:
                df=c.delta(z,res[ref])
                effect[ref]=dict(delta_pp=dict(zip(MS,df['delta'][IX])),ci95=dict(zip(MS,df['ci95'][:,IX].T)),
                       fold_delta_pp=df['fold'],new_GT=df['new'],damaged_GT=df['loss'])
            answers[p][k]=dict(ap_pct=dict(zip(MS,z['ap'][0,IX])),ref_delta=effect,rows=z['lengths'].sum(),
                               class_metrics=z['per_class'],reused_prior_score=k in archive)
        if stage=='reserve':
            d=res['J']['ap']-res['W']['ap']-res['G']['ap']+res['REF']['ap']
            answers[p]['INTERACTION']=dict(delta_pp=dict(zip(MS,d[0,IX])),
                     ci95=dict(zip(MS,np.quantile(d[1:601,IX],(.025,.975),axis=0).T)),fold_delta_pp=d[601:,0])
        np.savez_compressed(OUT/f'{stage}-{p}-score.npz',stems=stems,
             **{a+'_'+k:v[k] for a,v in res.items() if a not in archive for k in ('ap','winners','lengths')})
        del res,pr,archive
        gc.collect()
    return dict(cohort=meta,pools=answers,actual_new_score_calls=score_calls)

def mean_delta(z,arms):
    return {a:math.fsum(z['pools'][p][a]['ref_delta']['REF']['delta_pp']['mAP50-95'] for p in POOLS)/2
            for a in arms}

def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('NVIDIA_VISIBLE_DEVICES')=='none'
    assert os.sched_getaffinity(0)=={6} and (CG/'memory.swap.max').read_text().strip()=='0'
    check(CORE,CORE_SHA);check(CODE/'design.json',PLAN_SHA);check(CODE/'joint.py',ALGO_SHA)
    x=load_json(CODE/'design.json')
    alloc=x['votes']
    if len(alloc)!=22 or list(alloc)!=x['selection_order_vote']:raise ValueError('frozen plan order differs')
    published=load_json(check(OLD/'RESULT.json',OLD_RESULT))
    sys.path[:0]=[str(CODE),str(CORE.parent)]
    import core as c
    import joint as j
    fold=c.spec['folds'];assert fold['sha256']==FOLDS_SHA
    rows=c.P.read(c.Ev.checked(ROOT,fold))['folds']
    scene={r['stem']:str(r['scene']) for f in rows for r in f}
    oldd,reserve=j.base.scene_partition(c.stems,scene)
    pilot,added=j.pilot_partition(oldd,scene)
    if (len(pilot),len(added),len(reserve))!=(150,175,275):raise ValueError('joint fixed cohort sizes')
    sample=tuple(sorted(pilot,key=lambda s:sha256(f'JOINT-v1:admission:{s}'.encode()).digest())[:32])

    measured=Counter()
    sample_mode=False
    cap=j.base.capture; locate=j.loc_path
    def watch_cap(*a,**k):
        t=time.process_time(); z=cap(*a,**k)
        if sample_mode:measured['capture']+=time.process_time()-t
        return z
    def watch_loc(*a,**k):
        t=time.process_time(); z=locate(*a,**k)
        if sample_mode:measured['geometry']+=time.process_time()-t
        return z
    j.base.capture=watch_cap; j.loc_path=watch_loc

    def replay(p,stems,*,pick=None,lock=None,target=None,stats=None,events=None,progress_name):
        c.switch(p)
        spec=x['exact_physical_weight_vectors'][p]
        if tuple(c.labels)!=tuple(spec['ordered_slot_ids']) or not all(
              math.isclose(w,q,rel_tol=0,abs_tol=1e-12) for w,q in zip(c.ww,spec['old'])):
            raise ValueError('true mature physical weights differ')
        if pick is not None:
            for k,cfg in pick.items():
                out=j.intra_slots(j.to_slots(c.ww,j.base.MATURE_FAMILY,cfg['family']),j.base.MATURE_FAMILY,cfg['intra'])
                if not all(math.isclose(w,q,rel_tol=0,abs_tol=1e-12) for w,q in zip(out,spec['frozen_variants'][k])):
                    raise ValueError('fixed physical vote vector differs')
        for i,s in enumerate(stems,1):
            pp=[f[s] for _,f,_ in c.streams]
            if lock is None:a,r=j.discovery(c,pp,s,c.refs[p][s],pick)
            else:a,r=j.locked_factorial(c,pp,s,c.refs[p][s],alloc[lock[0]],lock[1])
            if target is None:raise ValueError('no stage owner')
            for k,bs in a.items():
                if len(bs)>100 or not all(c.valid_box(b) for b in bs):
                    raise ValueError('invalid final class/coords/score/Top100')
                frames=target.setdefault(k,{})
                if s in frames:raise ValueError('cannot repeat a frame/arm')
                frames[s]=bs
            for k,(m,e) in r.items():
                for a,b in m.items():stats.setdefault(k,Counter())[a]+=b
                if e:events.setdefault(k,[]).append((s,e))
            if i%12==0:resources()
            if i%25==0:print(progress_name,p,i,'cpu_s',cpu(),flush=True)

    def seal_all(name,stems,work,stats,events):
        s={p:pkl_save(name,p,stems,work[p],stats[p],events[p]) for p in POOLS}
        put(name+'-seal.json',dict(h600_scope='development',scope=len(stems),pools=s))
        return s

    pilot_work={p:{} for p in POOLS}; ps={p:{} for p in POOLS}; pe={p:{} for p in POOLS}
    initial=resources(); sample_mode=True
    for p in POOLS:replay(p,sample,pick=alloc,target=pilot_work[p],stats=ps[p],events=pe[p],progress_name='SMOKE_32')
    sample_mode=False; measured_cpu=resources()-initial
    C=measured['capture']/64.; G=measured['geometry']/64.; W=max(0.,measured_cpu/64.-C-G)/22.
    projected=resources()+1.20*(236*(C+G+22*W)+350*(C+G+4*W)+550*(2*C+1.2*G)+100.)
    put('admission.json',dict(frozen=FROZEN,verified_pairs=64,frames_per_pool=32,labels_opened=False,
             exact_stock_and_candidate_members=True,used_cpu_s=cpu(),predicted_cpu_s=projected,
             cost_s=dict(capture=C,all_geometry=G,one_additional_vote=W),
             valid_geometry_triggers=ps))
    print('EXACT_ADMISSION',cpu(),projected,ps,flush=True)
    if projected>MAXCPU:raise RuntimeError(('budget cannot cover frozen search',projected))

    for p in POOLS:replay(p,(s for s in pilot if s not in pilot_work[p]['REF']),pick=alloc,
       target=pilot_work[p],stats=ps[p],events=pe[p],progress_name='PILOT_UNLABELLED')
    sp=seal_all('pilot',pilot,pilot_work,ps,pe)
    del pilot_work,ps,pe;gc.collect()
    out_p=score(c,'pilot',pilot,scene,108,sp,published)
    pick_order=j.promote_pilot(alloc,mean_delta(out_p,alloc))
    put('pilot-result.json',dict(aggregate=out_p,advanced=list(pick_order),sealed=sp))
    print('PILOT_COMPLETE',pick_order,cpu(),flush=True)
    expansion_work={}; es={}; ee={}
    chosen={a:alloc[a] for a in pick_order}
    for p in POOLS:
        subset=pkl_load(sp[p],pilot)
        keep={'REF',*pick_order,*GEOM,*(f'BLIND-{g}' for g in GEOM)}
        expansion_work[p]={a:r for a,r in subset.items() if a in keep}
        del subset
        prior_geo=load_json(check(OUT/sp[p]['geo']['file'],sp[p]['geo']['sha256']))
        es[p]={a:Counter(r) for a,r in prior_geo['summary'].items()}
        ee[p]=prior_geo['events']
        replay(p,added,pick=chosen,target=expansion_work[p],stats=es[p],events=ee[p],progress_name='ADD_UNLABELLED')
    sd=seal_all('discovery',oldd,expansion_work,es,ee)
    del expansion_work,es,ee;gc.collect()
    out_d=score(c,'discovery',oldd,scene,182,sd,published)
    votes=mean_delta(out_d,pick_order); geom=mean_delta(out_d,GEOM)
    lock=j.lock_full(votes,geom)
    selection=dict(frozen=FROZEN,W=lock[0],G=lock[1],W_physical_config=alloc[lock[0]],
                vote_mean_pp=votes,geometry_mean_pp=geom,discovery_scope_seals=sd,
                reserve_had_already_been_exposed_via='prior W-LT and REF',
                any_this_trial_reserve_output_seen=False)
    sl=put('selection-lock.json',selection)
    put('discovery-result.json',out_d)
    print('SELECTION_LOCK',lock,sl['sha256'],votes,geom,cpu(),flush=True)
    forecast=resources()+1.20*(550*(2*C+1.2*G)+30.)
    put('reserve-forecast.json',dict(predicted_total_cpu_s=forecast,selection=sl))
    if forecast>MAXCPU:raise RuntimeError(('insufficient residual cost for locked factorial',forecast))

    rr={p:{} for p in POOLS}; rs={p:{} for p in POOLS}; re={p:{} for p in POOLS}
    for p in POOLS:replay(p,reserve,lock=lock,target=rr[p],stats=rs[p],events=re[p],progress_name='RESERVE_UNLABELLED')
    sr=seal_all('reserve',reserve,rr,rs,re)
    del rr,rs,re;gc.collect()
    check(OUT/sl['file'],sl['sha256'])
    out_r=score(c,'reserve',reserve,scene,182,sr,published)
    put('RESULT.json',dict(outcome='COMPLETE',frozen=FROZEN,plan_sha256=PLAN_SHA,core_sha256=CORE_SHA,
        pilot=out_p,discovery=out_d,reserve=out_r,selection=selection,
        seals=dict(pilot=sp,discovery=sd,selection=sl,reserve=sr),
        score_calls=sum(r['actual_new_score_calls'] for r in (out_p,out_d,out_r)),
        cpu_s=resources(),active_wall_s=time.monotonic()-START,gpu=0,production=0,test1000=0,sam=0))
    print('COMPLETE',cpu(),lock,flush=True)

if __name__=='__main__':
    try:main()
    except Exception as e:
        put('STOP.json',dict(outcome='ENGINEERING_OR_RESOURCE_STOP',type=type(e).__name__,detail=str(e),cpu_s=cpu(),
             wall_s=time.monotonic()-START))
        raise
