"""E1--E3 literal register/selection, two formerly sealed pools; no inference."""
from collections import Counter
import argparse,fcntl,gzip,hashlib,importlib.util,json,os,signal,sys,time
from pathlib import Path
import numpy as np
from assets import (ROOT,RUN,HOST,HOST_SHA,E05_SHA,SUBMIT_SHA,BASE_A,KNOWN,
                    sha,verify,read,canonical,ec_inputs,actual_witnesses,subgroup_inputs)
from mechanism import ARMS,POOLS,TS,ious,make_menu,outputs,permute
LIMIT=dict(cpu_s=600,wall_s=840,ram=4<<30,disk=192<<20,swap=0,gpu=0)
AUTH='Sentinel_97e7ac7038fc81919e1b813712b63a56'
UNIT='mmd-e13-fixed-list-20261219a.service'
SCOPE='E13_FIXED_MATURE_ECDET_ORDINARY_BYPASS_SAME_SEAT_NO_GTGATE'
SRC=Path(__file__).resolve().parent
OLD_GUARD=ROOT/'runs/ops/cpu-sidecar-guard-20261217a'
HIST=RUN/'ap-preservation-a-20261216a'
START=time.monotonic()

def py_module(p,n):
    s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s)
    s.loader.exec_module(m);return m

def write(p,x):
    q=p.with_suffix('.part')
    with q.open('x') as f:
        json.dump(x,f,indent=2,allow_nan=False,default=lambda v:v.tolist())
        f.write('\n');f.flush();os.fsync(f.fileno())
    os.link(q,p);q.unlink()

def guard(permit,out):
    p=read(permit)
    assert p['scope']==SCOPE and p['approval']==AUTH and p['unit']==UNIT and p['out']==str(out)
    assert p['limits']==LIMIT and p['sources']=={x:sha(SRC/x) for x in ('assets.py','mechanism.py','run_e13.py')}
    cg=Path('/sys/fs/cgroup') / Path('/proc/self/cgroup').read_text().strip().split('::')[1].lstrip('/')
    assert (cg.name==UNIT and os.sched_getaffinity(0)=={6} and os.getenv('INVOCATION_ID')
        and os.getenv('CUDA_VISIBLE_DEVICES')=='' and 'MMD_GPU_LOCK_FD' not in os.environ
        and int((cg/'memory.max').read_text())==LIMIT['ram'] and int((cg/'memory.swap.max').read_text())==0)
    reserved=read(OLD_GUARD/'state.json')['units'][UNIT]
    assert (reserved['cpus'],reserved['memory_ceiling'],reserved['swap_ceiling'])==([6],LIMIT['ram'],0)
    host=py_module(verify(HOST,HOST_SHA),'old_runtime_guard').RuntimeGuard(lambda x:print(json.dumps(x),flush=True))
    prev=-1
    def measure(checked=True):
        nonlocal prev
        z=dict(v.split() for v in (cg/'cpu.stat').read_text().splitlines());at=time.monotonic()
        d=dict(cpu_s=int(z['usage_usec'])/1e6,wall_s=at-START,mem_peak=int((cg/'memory.peak').read_text()),
               swap=int((cg/'memory.swap.current').read_text()),
               disk=sum(x.stat().st_size for x in out.rglob('*') if x.is_file()))
        if not checked:return d
        if at-prev>5:
            q=read(ROOT/'runs/ops/training-queue/state.json')
            if q.get('release_fence') or any(v['status']=='running' for v in q['tasks']):
                raise RuntimeError('ORIGINAL_QUEUE_ACTIVITY: no co-admission for this unit')
            prev=at
        host.check()
        if d['cpu_s']>=LIMIT['cpu_s']-10 or d['wall_s']>=LIMIT['wall_s']-10 or d['swap'] or d['disk']>=LIMIT['disk']-(8<<20):
            raise TimeoutError('FROZEN_CPU_ENVELOPE')
        return d
    return measure

def create_banks(out,measure):
    sys.path.insert(0,str(ROOT));verify(ROOT/'e05_competition_eval.py',E05_SHA);verify(ROOT/'postproc_eval.py',SUBMIT_SHA)
    from e05_competition_eval import Box,valid_box,IOU_THRESHOLDS
    from postproc_eval import submit,CUTOFF
    assert np.array_equal(TS,np.asarray(IOU_THRESHOLDS))
    box=lambda q:Box(int(q[0]),tuple(q[1:5]),float(q[5]))
    sc,stems=canonical();inputs=ec_inputs();rf,lt=actual_witnesses(stems,box,np)
    bypool={};counts={}
    for pool in POOLS:
        t0=measure(); frames={}; cnt=Counter();i=-1
        with gzip.open(inputs[pool],'rt') as bank:
            for i,l in enumerate(bank,1):
                s,z=json.loads(l)
                assert i<=600 and stems[i-1]==s
                frames[s]=make_menu(z,rf[s],lt[s],box,valid_box,submit,CUTOFF,cnt)
                if frames[s]['menus']:cnt['images_with_action']+=1
                if i%30==0:
                    m=measure()
                    if i==30:
                        cpu=(m['cpu_s']-t0['cpu_s'])*1.20
                        wall=(m['wall_s']-t0['wall_s'])*1.20
                        rem=1170 if pool==POOLS[0] else 570
                        projected=dict(cpu=m['cpu_s']+cpu*rem/30+120,
                                       wall=m['wall_s']+wall*rem/30+150)
                        write(out/f'{pool}-prefix30.json',dict(measured=m,projection=projected,
                            actions=cnt['sat_menu_positions'],labels_opened=False))
                        if projected['cpu']>LIMIT['cpu_s'] or projected['wall']>LIMIT['wall_s']:
                            raise TimeoutError('FROZEN_PREFIX_FORECAST')
                    if i%150==0:print(pool,i,m,flush=True)
        assert i==600 and list(frames)==stems
        permute(frames,cnt)
        p=out/f'{pool}-sealed.jsonl.gz'
        groups=read(verify(ROOT/sc['folds']['path'],sc['folds']['sha256']))['folds']
        scene={q['stem']:str(q['scene']) for g in groups for q in g}
        scene_action=Counter()
        for s,f in frames.items():
            if f['menus']:scene_action[scene[s]]+=len(f['menus'])
        cnt['scenes_with_action']=len(scene_action)
        cnt['max_one_scene_sat_positions']=max(scene_action.values(),default=0)
        arm_sig={a:hashlib.sha256() for a in ARMS}
        with gzip.open(p,'xt',compresslevel=1) as f:
            for j,(s,d) in enumerate(frames.items(),1):
                if j%60==0:measure()
                z=outputs(d,box,submit)
                seats=[[i,m['oi'],m['ci'],m['g'],m['p']] for i,m in d['menus'].items()]
                f.write(json.dumps([s,z,seats],separators=(',',':'),allow_nan=False)+'\n')
                for a,b in z.items():arm_sig[a].update(json.dumps(b,separators=(',',':'),allow_nan=False).encode()+b'\n')
        with p.open('rb') as f:os.fsync(f.fileno())
        bypool[pool]={'sha256':sha(p),'outputs':{a:h.hexdigest() for a,h in arm_sig.items()}}
        counts[pool]=dict(cnt)
    write(out/'label-free-seal.json',dict(scope=SCOPE,source_bank=KNOWN,sha=bypool,
        action_census=counts,rows_per_pool=600,read_labels_prior=False))
    return sc,stems,bypool,counts

def pair(a,r):
    u,v=a['winners']>=0,r['winners']>=0;de=a['ap']-r['ap']
    return dict(ap_delta_pp=de[0],scene_paired_ci95_pp=np.quantile(de[1:601],(.025,.975),axis=0),
                fold_map_delta_pp=de[601:606,0],new_scene145_map_delta_pp=de[606,0],
                shared455_map_delta_pp=de[607,0],new_gt_by_iou=(u&~v).sum(0),loss_gt_by_iou=(v&~u).sum(0),
                per_class_delta_pp=(a['per_class']-r['per_class']).mean(1))

def count_duplicates(kept,gt,stems,win,keys):
    dup=np.zeros(10,dtype=int)
    for s in stems:
        m=ious(kept[s],[[b.category,*b.xywh,b.confidence] for b in gt[s]])
        if not len(m):continue
        cov=m.max(axis=1,initial=0.)[:,None]>=TS
        for j in range(len(gt[s])):
            for t,r in enumerate(win[keys[s,j]]):
                if r>=0:cov[r,t]=False
        dup+=cov.sum(0)
    return dup

def evaluate(out,sc,stems,bypool,counts,measure):
    sys.path.insert(0,str(HIST))
    verify(HIST/'assess.py','8489724d31cfff6d7f11cfc85e6493d5e01022a5043123bc7076363b7b1cf94d')
    import assess as S
    S.ledger.Counter=Counter
    from r38_r39_evaluate import truth_inputs,unpack
    from e05_competition_eval import CLASSES
    gt,_=truth_inputs(ROOT,sc,stems)
    group,new=subgroup_inputs(sc,stems)
    ids={g:i for i,g in enumerate(sorted({q[0] for q in group.values()}))}
    ix=np.asarray([ids[group[s][0]] for s in stems])
    draws=np.random.default_rng(20261207).multinomial(364,np.full(364,1/364),size=600)[:,ix]
    weights=np.vstack([np.ones(600,dtype=int),draws,*[[int(group[s][1]==k) for s in stems] for k in range(5)],
        [int(s in new) for s in stems],[int(s not in new) for s in stems]])
    gtclasses=np.array([np.bincount([x.category for x in gt[s]],minlength=12) for s in stems])
    keys={(s,j):i for i,(s,j) in enumerate((s,j) for s in stems for j in range(len(gt[s])))}
    final={}
    for pool in POOLS:
        p={a:{} for a in ARMS}
        with gzip.open(verify(out/f'{pool}-sealed.jsonl.gz',bypool[pool]['sha256']),'rt') as f:
            for i,l in enumerate(f):
                s,z,_=json.loads(l);assert stems[i]==s
                for k,v in z.items():p[k][s]=v
        assert all(list(z)==stems for z in p.values())
        h=bypool[pool]['outputs'];met={};pack={};unique={}
        for a in ARMS:
            measure()
            if h[a] in unique:
                old=unique[h[a]]
                assert p[a]==p[old]
                met[a]=met[old];pack[a]={**pack[old],'reuse_exact_arm':old}
                continue
            z=S.assess_arm(unpack(p[a]),gt,stems,weights,gtclasses,keys,None,f'E13-{pool}-{a}');met[a]=z
            unique[h[a]]=a
            pack[a]=dict(overall_percent=float(z['ap'][0,0]),ap_by_iou_percent=z['ap'][0,1:11],
                           per_class_percent=dict(zip(CLASSES,z['per_class'])),fold_mAP_percent=z['ap'][601:606,0],
                           held145_mAP_percent=z['ap'][606,0],shared455_mAP_percent=z['ap'][607,0],
                           duplicate_FPs_by_iou=count_duplicates(p[a],gt,stems,z['winners'],keys),
                           rows=z['lengths'].sum(),TP=z['tp'],FP=z['fp'])
        assert abs(pack['A']['overall_percent']-100*BASE_A[pool])<1e-8
        d={f'{a}-{r}':pair(met[a],met[r]) for a,r in [('O','A'),('C','A'),('C','O'),('G','A'),
                                                       ('G','O'),('G','C'),('G','P'),('P','A')]}
        final[pool]=dict(arms=pack,paired=d,census=counts[pool])
    return final

def run(permit,out):
    assert out.is_absolute() and out.parent.is_relative_to(RUN) and not out.exists()
    with (OLD_GUARD/'replay-heavy.lock').open('rb') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        get=guard(permit,out);out.mkdir(mode=0o700)
        signal.signal(signal.SIGTERM,lambda *_: (_ for _ in ()).throw(InterruptedError('termination protection')))
        signal.signal(signal.SIGXCPU,lambda *_: (_ for _ in ()).throw(TimeoutError('CPU limit protection')))
        try:
            sc,s,h,c=create_banks(out,get)
            if sum(c[k].get('sat_menu_positions',0) for k in POOLS)==0:
                write(out/'terminal.json',dict(outcome='NO_MEASURABLE_ACTION',resources=get(),
                      seal_sha256=sha(out/'label-free-seal.json'),known_a=BASE_A))
                return
            r=evaluate(out,sc,s,h,c,get)
            report=out/'report.json'
            write(report,dict(outcome='COMPLETE_E1_E3',pool=r,resources=get(),
                no_Test1000=True,no_GPU=True,no_refit=True,scope=SCOPE,seal_sha256=sha(out/'label-free-seal.json')))
            write(out/'terminal.json',dict(outcome='COMPLETE',report_sha256=sha(report),resources=get(False)))
        except BaseException as e:
            write(out/'terminal.json',dict(outcome='ENGINEERING_OR_RESOURCE_STOP',error=repr(e),resources=get(False),
                label_free_sealed=(out/'label-free-seal.json').exists(),science_negative=False))
            raise

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--permit',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();run(a.permit,a.out)
