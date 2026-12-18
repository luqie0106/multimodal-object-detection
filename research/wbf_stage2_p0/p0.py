"""Only the approved fixed-set P13E2-IRX-LB P0. No tuning, pipeline or GT action input."""
from collections import Counter
from dataclasses import replace
import gzip
import importlib.util
from importlib.metadata import version
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time

ROOT = Path('/home/luqie/projects/mmd')
RUN = ROOT/'runs/research/wbf-stage2-p0-20261218a'
OLD = ROOT/'runs/research/astra-codetr-l6-b10-append-dual-20261218a'
UNIT = 'mmd-wbf-stage2-p0-20261218a.service'
POOL, ARM = 'P13E2', 'P13E2-LB'
RULE = '89e3744c2d2272d5535aae0d2387ca92919a53e0'
ORIGINAL = 'd71d35ccc2566ce99ccbbb99c60767f54e99e549'
PINS = {'complete.json':'ca2b9b4eaea77d653b91bde1a5738db7fd3e581ce027b601e1856cf8387cfa93',
        'e6_mature_replay.py':'9ed0ad9c748fbe45b0e377956a155a4a8913914fe9453b9f78528a74b800fbfd',
        'lb_frozen_mature_replay.py':'54b81d73de645f0df33031a968d84c45c1a5a696a1ec83bd1b6560ebbebb7ec9',
        'ledger/P13E2-LB.json.gz':'f52e7eb6bec753ded463aac6bbc1779eb00c68fc16c48fe76c436fab5572e6d6'}
SCENES = ROOT/'runs/val/mmd-r4-claude-diagnostics/scene_lists.json'
SCENES_SHA = '130c5025503c85d13d6a2634d968052f67df1267370f0b7bd4301837ec4a5964'
NAMES = ('F1/a1024','F1/b2long_1024','F1/a1152','F1/b1152','F1/b1024_flip',
         'F1/a1024_flip','F1/r0_1024','F1/r1_1280','F1/r1_1280_flip','F1/r1_1536',
         'F1/r1_tiles_2x2','F1/b2long_1280','RT1400-1024','DEIM-Native-Final',
         'RF-native-Final','FullLocal-A','R6','R7','XFinal','C3','Best','C4',
         'R45Final','R45Best','ECDet')
# Existing mature physical-family contract (vote_geometry/prototype.py @19013cfa).
FAMILY = (*('YOLO',)*12,'RT','DFINE','RF','DEIMv2','DFINE','DEIMv2',
          'DEIMv2','DEIMv2','DEIMv2','DFINE','LT','LT','IRX')
L, B, ARMS = 25, 26, ('G10','G01','G00','WIT')
TS = tuple(float(f'{j/100:.2f}') for j in range(50,100,5))
PRIOR = None


def mod(path,name):
    spec = importlib.util.spec_from_file_location(name,path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def mass(row):
    return float(row[1])


def corners(row):
    return tuple(map(float,row[4:8]))


def slot(row):
    return int(row[3])


def average(box, members, remove, W):
    kept = [m for m in members if slot(m) not in remove]
    if len(kept) == len(members):
        return box
    assert kept and all(mass(m)>0 for m in kept)
    # WBF's exact native single-member corner path, or the original float32
    # accumulator on the true remaining members in their original order.
    row = kept[0] if len(kept)==1 else W.get_weighted_box(kept,'avg')
    x,y,X,Y = corners(row)
    return replace(box,xywh=((x+X)/2,(y+Y)/2,X-x,Y-y))


def native_key(box, weight):
    return (int(box.category),float(box.confidence)*weight,
            tuple(max(0.,min(1.,v)) for v in box.xyxy))


def witness(box, members, native, iou, stats):
    reps = {}
    for m in members:
        q=slot(m)
        if q<25 and (FAMILY[q] not in reps or mass(m)>mass(reps[FAMILY[q]])):
            reps[FAMILY[q]]=m
    stats['witness_families_'+str(len(reps))]+=1
    if not reps:
        return box, 'centroid'
    def count(x):
        return sum(iou(x,corners(r))>=t for r in reps.values() for t in TS)
    best, val, selected=box,count(box.xyxy),'centroid'
    for q in (L,B):  # frozen source tie order; keep the existing winner on a tie
        for m in members:
            if slot(m)!=q:
                continue
            original=native[q][(int(m[0]),mass(m),corners(m))]
            gain=count(original.xyxy)
            if gain>val:
                best,val,selected=replace(box,xywh=original.xywh),gain,('L' if q==L else 'B')
    return best,selected


def observe(core, pp, stem, expected, dual=False):
    from e05_competition_eval import iou,valid_box
    old_fuse,old_pool,old_nms=core.fuse,core.make_pool,core.nms
    saved={}
    def traced(views,thr,weights):
        assert thr==.75 and list(weights)==core.ww.tolist()
        a,m=core.trace(views,thr)
        if dual:
            assert a==old_fuse(views,thr,weights),'audit trace differs from original WBF'
        saved.update(fused=a,members=m)
        return a
    def pool(*a,**k):
        z=old_pool(*a,**k)
        saved['pool']=z
        return z
    def nms(rows,t):
        assert t==.9 and 'ranked' not in saved
        saved['ranked']=rows
        return old_nms(rows,t)
    try:
        core.fuse,core.make_pool,core.nms=traced,pool,nms
        stock=core.compose(pp,stem,'REF')['REF']
    finally:
        core.fuse,core.make_pool,core.nms=old_fuse,old_pool,old_nms
    assert stock==expected, f'Pointwise physical LB seat differs: {stem}'
    before,kinds=saved['pool']; ranked=saved['ranked']
    assert len(before)==len(kinds)==len(ranked) and len(stock)<=100
    assert all(x.category==y.category and x.xywh==y.xywh for x,y in zip(before,ranked))
    pos={id(row):i for i,row in enumerate(ranked)}
    clusters={id(row):i for i,row in enumerate(saved['fused'])}
    assert len(pos)==len(ranked) and len(clusters)==len(saved['members'])
    native={q:{native_key(b,2.):b for b in pp[q]} for q in (L,B)}
    assert all(len(native[q])==len(pp[q]) for q in native),f'ambiguous native identity: {stem}'
    result={a:list(stock) for a in ARMS}; stats=Counter(seats=len(stock)); moved=[]
    for j,box in enumerate(stock):
        k=pos[id(box)]; kind=int(kinds[k])
        assert kind in (0,1,2)
        if kind:
            stats['bypass_'+str(kind)]+=1
            continue
        idx=clusters[id(before[k])]; ms=saved['members'][idx]
        source={slot(m) for m in ms}
        assert source and source<=set(range(27))
        flags=(L in source,B in source)
        stats['wbf']+=1
        if not any(flags):
            stats['old_only']+=1
            continue
        if not any(q<25 for q in source):
            stats['new_only']+=1; stats['new_only_'+''.join(map(str,map(int,flags)))]+=1
            continue
        stats['mixed']+=1; stats['mixed_'+''.join(map(str,map(int,flags)))]+=1
        stats['L_rows']+=sum(slot(m)==L for m in ms);stats['B_rows']+=sum(slot(m)==B for m in ms)
        w,tag=witness(box,ms,native,iou,stats)
        stats['wit_select_'+tag]+=1
        xx=(average(box,ms,{B},core.W),average(box,ms,{L},core.W),average(box,ms,{L,B},core.W),w)
        ds=[]
        for a,z in zip(ARMS,xx):
            assert (z.category,z.confidence)==(box.category,box.confidence) and valid_box(z)
            stats[a+'_changed']+=int(z.xywh!=box.xywh)
            result[a][j]=z
            ds.append([max(abs(v-u) for v,u in zip(z.xyxy,box.xyxy)),1.-iou(z.xyxy,box.xyxy)])
        moved.append((j,idx,*map(int,flags),tag,ds))
    assert stats['seats']==stats['wbf']+stats['bypass_1']+stats['bypass_2']
    assert stats['wbf']==stats['old_only']+stats['new_only']+stats['mixed']
    for rows in result.values():
        assert tuple((b.category,b.confidence) for b in rows)==tuple((b.category,b.confidence) for b in expected)
    return result,stats,moved


def run():
    import numpy as np
    from e05_competition_eval import CLASSES, score_competition
    from threadpoolctl import threadpool_limits
    global PRIOR
    assert Path.cwd()==ROOT and os.environ['CUDA_VISIBLE_DEVICES']=='' and os.sched_getaffinity(0)=={6}
    t0=time.monotonic()
    # This module only defines loaders; no execution or label access at import.
    sys.path.insert(0,str(OLD))
    import e6_mature_replay as p
    PRIOR=p
    assert p.sha(Path(__file__))==(RUN/'source.sha256').read_text().strip()
    assert all(p.sha(OLD/k)==v for k,v in PINS.items()) and p.sha(SCENES)==SCENES_SHA
    prior=mod(OLD/'lb_frozen_mature_replay.py','approved_four_arm_loading_only')
    p.UNIT=UNIT
    cg=p.cgroup()
    assert (cg/'memory.swap.max').read_text().strip()=='0'
    assert int((cg/'memory.max').read_text())==5<<30
    resource.setrlimit(resource.RLIMIT_CPU,(473,477))
    signal.signal(signal.SIGXCPU,lambda *_: (_ for _ in ()).throw(TimeoutError('CPU limit')))
    guard=p.mod(p.GUARD,'existing_host_guard').RuntimeGuard(lambda a:print(json.dumps(a),flush=True))
    io_last,io_high=0.,0
    def check(extra=0):
        nonlocal io_last,io_high
        guard.check()
        now=time.monotonic()
        if now-io_last>=5:
            io_last=now
            full=float(next(s.split()[1].split('=')[1] for s in Path('/proc/pressure/io').read_text().splitlines() if s.startswith('full ')))
            io_high=io_high+1 if full>=4.0 else 0
            if io_high>=4:raise OSError('Sustained host I/O full pressure; protect other work')
        if p.usage(cg)['cpu_s']+extra>=474 or time.monotonic()-t0>=880:
            raise TimeoutError('P0 hard budget forecast/protection')
    check()
    old=p.read(OLD/'complete.json')
    assert old['outcome']=='FINISHED_EXACT_ALL_ARMS' and old['core_sha256']==p.CORE_SHA
    old_arm=old['pools'][POOL]['arms']['LB']
    assert old_arm['streams']==27 and old_arm['weights_sum']==46.5 and old_arm['prediction_sha256']==PINS[f'ledger/{ARM}.json.gz']
    env=p.read(p.MANIFEST)['environment']
    assert {k:version(k) for k in env}==env and p.sha(p.CORE)==p.CORE_SHA
    assert p.sha(ROOT/p.read(p.MANIFEST)['inputs']['C3']['path'])==p.C3_SHA
    core=p.mod(p.CORE,'exact_existing_irx_p13')
    bank_l,lid=p.bank(core); bank_b=prior.swb(core)
    assert lid==old['L']['identity'] and sum(map(len,bank_b.values()))==old['B']['nms70_rows']
    assert tuple(core.labels)==NAMES and core.ww[core.labels.index('C3')]==4.
    core.switch(POOL)
    anchor=p.ANCHORS[POOL]; pins=(anchor[2],p.sha(core.DATA/'fixed_pool'/POOL/'predictions.json.gz'))
    assert pins==(old['pools'][POOL]['ref_sha256'],)*2
    with gzip.open(OLD/f'ledger/{ARM}.json.gz','rt') as f:
        stock=core.take(json.load(f))
    total=Counter(); stats_by_frame={}; rows={a:{} for a in ARMS}; moves={}; timing=[]
    with threadpool_limits(limits=1),prior.append(core,np,2) as before:
        assert core.ww.tolist()==[float(x) for x in before]+[2.,2.] and core.ww.sum()==46.5
        for n,s in enumerate(core.stems,1):
            t=time.process_time()
            pp=[r[s] for _,r,_ in core.streams]+[bank_l[s],bank_b[s]]
            z,c,m=observe(core,pp,s,stock[s],dual=n<=32)
            for a in ARMS:
                rows[a][s]=z[a]
            total.update(c); stats_by_frame[s]=dict(c); moves[s]=m
            timing.append(time.process_time()-t)
            if n%16==0 or n==600:check()
            if n==32:
                # Charge the true witness check (dual implementation), not
                # repeat first32; forecast with the conservative dual mean.
                used=p.usage(cg)['cpu_s']; estimate=used+sum(timing)/32*(600-32)+105
                p.publish(RUN/'admission.json',dict(state='PASS' if estimate<474 else 'STOP_BUDGET',
                  exact_sealed_lb_and_wbf_images=32,label_access=False,resources=p.usage(cg),
                  estimated_total_cpu_s=estimate,reserved_scoring_serialization_cpu_s=105,counts=dict(total)))
                print('P0_ADMISSION',round(estimate,3),dict(total),flush=True)
                check(estimate-used)
    assert len(rows['G00'])==len(core.stems)==600
    assert all(list(r)==core.stems for r in rows.values()) and total['seats']==old_arm['rows']
    assert total['mixed']>0
    # No GT or prior correctness flags are opened until every action seals.
    artifacts={a:p.save_preds(RUN,a,r) for a,r in rows.items()}
    with gzip.open(RUN/'seat-ledger.json.gz','xt') as f:
        json.dump(dict(counts=stats_by_frame,moves=moves),f,separators=(',',':'),allow_nan=False)
    artifacts['seat-ledger']=p.sha(RUN/'seat-ledger.json.gz')
    p.publish(RUN/'coordinate-seal.json',dict(protocol=RULE,reference=ORIGINAL,pins=PINS,
      source=p.sha(Path(__file__)),artifacts=artifacts,counts=dict(total),images=600,
      same_seat_category_score_order_every_arm=True,labels_used=False,resources=p.usage(cg)))
    check()
    del bank_l,bank_b,pp
    S,gt,ws,cnt,keys=core.evaluation()
    # G11 bootstrap/AP/fold/winners were already frozen in the original four-arm
    # run. Only sub-split AP is newly calculated for that unchanged endpoint.
    baseline_path=OLD/f'ledger/{ARM}.npz'
    with np.load(baseline_path,allow_pickle=False) as ar:
        assert ar['stems'].tolist()==core.stems and ar['winners'].shape==(4028,10)
        baseline={k:ar[k] for k in ('ap','winners','per_class','lengths')}
    assert np.array_equal(baseline['ap'][0],old_arm['ap'])
    assert np.array_equal(baseline['per_class'],old_arm['per_class'])
    assert np.array_equal(baseline['lengths'],[len(stock[s]) for s in core.stems])
    scene=p.read(SCENES)
    assert len(scene['novel'])==145 and len(scene['shared'])==455 and set(scene['novel']).isdisjoint(scene['shared'])
    assert set(scene['novel'])|set(scene['shared'])==set(core.stems)
    def subset(ref,st):
        mask=set(st); rs=[s for s in core.stems if s in mask]
        z=score_competition({s:gt[s] for s in rs},{s:ref[s] for s in rs})
        return [100*z['mAP50-95'],*[100*v for v in z['by_iou'].values()]]
    def sub(ref):return {k:subset(ref,v) for k,v in scene.items()}
    subs={'G11':sub(stock)}
    scored={'G11':baseline}
    for a in ARMS:
        check()
        with threadpool_limits(limits=1):
            scored[a]=S.assess_arm(rows[a],gt,core.stems,ws,cnt,keys,None,a)
        aa=scored[a]; subs[a]=sub(rows[a]);
        np.savez_compressed(RUN/(a+'.npz'),stems=core.stems,**{k:aa[k] for k in ('ap','per_class','winners','lengths')})
        p.publish(RUN/(a+'.json'),dict(AP=aa['ap'][0],per_class=aa['per_class'],scenes=subs[a],resources=p.usage(cg)))
    def contrast(coeff):
        d=sum(scored[a]['ap']*w for a,w in coeff.items())
        return dict(delta_pp=d[0],scene_paired_95_ci_pp=np.quantile(d[1:601],[.025,.975],axis=0),folds_pp=d[601:,0],
           by_scene_pp={k:sum(np.asarray(subs[a][k])*w for a,w in coeff.items()) for k in scene},
           by_class_pp=dict(zip(CLASSES,sum(scored[a]['per_class'].mean(1)*w for a,w in coeff.items()))))
    ap={a:dict(AP=v['ap'][0],per_class=v['per_class'],by_scene=subs[a]) for a,v in scored.items()}
    effects={a+'-G11':contrast({a:1,'G11':-1}) for a in ARMS}
    effects['G11-G00']=contrast({'G11':1,'G00':-1})
    effects['L_at_B0']=contrast({'G10':1,'G00':-1});effects['L_at_B1']=contrast({'G11':1,'G01':-1})
    effects['B_at_L0']=contrast({'G01':1,'G00':-1});effects['B_at_L1']=contrast({'G11':1,'G10':-1})
    effects['interaction']=contrast({'G11':1,'G10':-1,'G01':-1,'G00':1})
    # TP identities are official GT indices; seat remains unchanged, but matching may differ.
    hits={}
    g11=baseline['winners']>=0
    for a in ARMS:
        z=scored[a]['winners']>=0
        hits[a]=dict(rescued=(z&~g11).sum(0),damaged=(g11&~z).sum(0),retained=(z&g11).sum(0),base=g11.sum(0))
    displacement={}
    for i,a in enumerate(ARMS):
        arr=np.array([m[-1][i] for z in moves.values() for m in z],float)
        act=arr[arr[:,0]>0]
        displacement[a]=dict(changed=len(act),affected_images=sum(any(m[-1][i][0]>0 for m in v) for v in moves.values()),
           norms=('max absolute normalized edge displacement','1-IoU(old,new)'),
           action_only_quantile_50_90_99=np.quantile(act,[.5,.9,.99],axis=0) if len(act) else None)
    assert all(total[a+'_changed']==d['changed'] for a,d in displacement.items())
    check()
    p.publish(RUN/'complete.json',dict(state='COMPLETED_APPROVED_P0_ONLY',rule=RULE,reference=ORIGINAL,
      resources=p.usage(cg), wall_s=time.monotonic()-t0,scope='P13E2 IRX LB fixed S0 seats only',
      classes=CLASSES,metrics=S.META,ap=ap,effects=effects,counts=dict(total),displacement=displacement,
      official_gt_hits_vs_G11=hits, p13_full_pipeline_delta_pp=old_arm['paired']['delta'][0],
      original_G11_AP_array_sha256=p.sha(baseline_path), sealed_actions=p.sha(RUN/'coordinate-seal.json'),
      score_order_class_count_frozen=True,gpu=False,production=False,test1000=False,no_New_ARM=True))


if __name__=='__main__':
    try:run()
    except BaseException as e:
        if PRIOR is not None:
            PRIOR.publish(RUN/'failed.json',dict(state='ENGINEERING_STOP',error=repr(e),resources=PRIOR.usage(PRIOR.cgroup())))
        raise
