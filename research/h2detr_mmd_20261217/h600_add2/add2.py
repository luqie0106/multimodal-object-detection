"""One prespecified additive H2 M replay. Uses no GPU, no new forward or tuning."""
from __future__ import annotations
import gzip, json, math, os, pickle, resource, signal, sys, time
from dataclasses import replace
from pathlib import Path

APPROVAL='Sentinel_0182e1e928388191a65350a026fcbdce'
ROOT=Path('/home/luqie/projects/mmd')
OUT=Path(__file__).resolve().parent
WORK=ROOT/'runs/research/astra-h2detr-h600-eval-20261218a/result'
LIB=ROOT/'runs/research/astra-h2detr-h600-prep-20261218a'
STAGE2=ROOT/'runs/research/mature-replay-20261217a/stage2-recovery'
RAW_SHA='fdf00a1a1775a54f42465fc138161b1998ed64ba54afc56d962ebfd6c9df7a8b'
RECEIPT_SHA='ed675577bb557a810c7a9f9cff347083d6a4add63cc0554d7fa081f021c84fb0'
OLD_METRICS_SHA='a8fea361d18c4c3984fceadd1cdfcdec264700ea8941d24a2c7b2b0caefdf295'
FINISH_SHA='7ab14b1dd2c2f032e5c2901d6d52ad55d588b01b7d564c2f707a357f411a4de2'
CORE_SHA='4299242d61acc47a0d83d70710de67942832648a2ad225b1435dc2a9035311d9'
CUTOFF=.001
H2_WEIGHT=2.
NMS_FRONT=.70
WBF=.75
NMS_BACK=.90
CPU_MAX=480

def gate(sig, _frame):
    raise TimeoutError('CPU/systemd bound: '+str(sig))

def go():
    assert __debug__ and sys.argv[1:]==[APPROVAL] and Path.cwd()==ROOT
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and len(os.sched_getaffinity(0))==1
    import fcntl
    with (ROOT/'runs/ops/cpu-sidecar-guard-20261217a/replay-heavy.lock').open('a+') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()

def run():
    import numpy as np
    sys.path[:0]=[str(LIB),str(STAGE2),str(ROOT)]
    from h2_h600 import chk,dataset_contract,j,put,sha,MAN_SHA,WEIGHT,POOL_TOTALS
    start=time.monotonic()
    result=dict(status='ENGINEERING_STOP',approval=APPROVAL,no_gpu=True,no_Test1000=True)
    signal.signal(signal.SIGXCPU,gate);signal.signal(signal.SIGTERM,gate)
    resource.setrlimit(resource.RLIMIT_CPU,(CPU_MAX-5,CPU_MAX))
    def rss():return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    disk=lambda:sum(p.stat().st_size for p in OUT.iterdir() if p.is_file())
    disk_before=disk()
    def pressure():
        m=Path('/proc/meminfo').read_text()
        available=int(next(l.split()[1] for l in m.splitlines() if l.startswith('MemAvailable:')))*1024
        if available<3*(1<<30):
            raise RuntimeError(('sidecar host memory reserve reached',available))
    try:
        pressure()
        assert sha(STAGE2/'core.py')==CORE_SHA
        assert (OUT/'frozen-plan.json').is_file()
        frozen=j(OUT/'frozen-plan.json')
        assert frozen['weights']=={'P2E2':[38.5,40.5],'P13E2':[42.5,44.5]} and frozen['H2_new_stream_weight']==H2_WEIGHT
        assert frozen['candidate_sha256']==RAW_SHA and frozen['approval']==APPROVAL
        _,_,stems=dataset_contract(ROOT)
        old=j(chk(WORK/'complete.json',FINISH_SHA))
        rc=j(chk(WORK/'native.receipt.json',RECEIPT_SHA))
        expected=j(chk(WORK/'metrics.json',OLD_METRICS_SHA))
        assert old['outcome']=='FORMAL_COMPLETE' and old['score_sha256']==OLD_METRICS_SHA and old['Test1000_read'] is False
        assert rc['images']==600 and rc['train_overlap']==0 and rc['views']==['id','hflip'] and rc['weights']==WEIGHT
        assert rc['raw_sha256']==RAW_SHA and rc['manifest_sha256']==MAN_SHA
        with gzip.open(chk(WORK/'native.json.gz',RAW_SHA),'rt') as f:raw=json.load(f)
        assert set(raw)==set(stems) and len(raw)==600
        for s,v in raw.items():
            assert set(v)=={'id','hflip'}
            for rows in v.values():
                assert 0<len(rows)<=300 and all(len(r)==6 and all(math.isfinite(x) for x in r)
                    and r[0]==int(r[0]) and 0<=r[0]<12 and min(r[3:5])>0 and 0<=r[5]<=1 for r in rows),s
        import core as O
        assert Path(O.__file__).resolve()==STAGE2/'core.py' and set(O.stems)==set(raw)
        from postproc_eval import fuse,submit
        from r9_cpu.d2_rt_duplicates_lib import nms
        from research.r44_production.fusion import make_pool,pool_features
        labels=[n for n,*_ in O.streams]; assert len(labels)==25 and len(set(labels))==25 and labels.count('C3')==1 and 'H2-M' not in labels
        h2=O.E.unpack({s:raw[s]['id']+raw[s]['hflip'] for s in O.stems})
        native_views={m:sum(len(v[m]) for v in raw.values()) for m in ('id','hflip')}
        del raw
        h2={s:nms([b for b in rows if b.confidence>=CUTOFF],NMS_FRONT) for s,rows in h2.items()}
        put(OUT/'ingress.json',dict(source=RAW_SHA,sealed_views_rows=native_views,one_stream=True,
            total_post_native_nms_rows=sum(map(len,h2.values())),frames=600))
        preds={}
        for pool_name,total in POOL_TOTALS.items():
            O.switch(pool_name);w=O.ww.tolist()
            assert sum(w)==total and w[labels.index('C3')]==4
            ref={};add={};wp=w+[H2_WEIGHT]
            for i,s in enumerate(O.stems):
                if i%50==0: pressure()
                per=[b[s] for _,b,_ in O.streams]
                witnesses=[per[O.ix[k]] for k in ('R6','R7')]
                def predict(inputs,ww,tw):
                    p,kinds=make_pool(fuse(inputs,WBF,ww),O.c4[s],O.best[s],tw,O.cfg['best_weight'])
                    u=np.clip(O.heads[O.fold[s]].predict(pool_features(p,*witnesses,kinds,'TransferExpanded')),.001,1.)
                    return submit(nms([replace(b,confidence=float(np.sqrt(b.confidence*c))) for b,c in zip(p,u)],NMS_BACK),0)
                ref[s]=predict(per,w,total)
                row=lambda b:(b.category,tuple(b.xywh),b.confidence)
                assert list(map(row,ref[s]))==list(map(row,O.refs[pool_name][s])),(pool_name,'REF mismatch',s)
                add[s]=predict(per+[h2[s]],wp,total+H2_WEIGHT)
            preds[pool_name+'/REF']=ref;preds[pool_name+'/H2-add2']=add
            print('REPLAY_EXACT',pool_name,len(ref),sum(map(len,ref.values())),sum(map(len,add.values())),flush=True)
        p=OUT/'sealed-arms.pkl';tmp=p.with_suffix('.tmp')
        with tmp.open('xb') as f:pickle.dump(preds,f,5);f.flush();os.fsync(f.fileno())
        os.replace(tmp,p)
        S,truth,ws,cnt,keys=O.evaluation()
        table={k:S.assess_arm(v,truth,O.stems,ws,cnt,keys,None,k) for k,v in preds.items()}
        result_data={}
        for name in POOL_TOTALS:
            ref,alt=(table[name+'/'+k] for k in ('REF','H2-add2'))
            r,a=ref['ap'],alt['ap'];d=a-r
            assert len(r)==len(a)==606
            assert abs(r[0,0]-expected['stats'][name+'/REF']['mAP_and_AP50_to_AP95'][0])<1e-10
            old,new=ref['winners']>=0,alt['winners']>=0
            result_data[name]=dict(ref_map=float(r[0,0]),add_map=float(a[0,0]),delta_pp=float(d[0,0]),
                ref_ap=r[0],add_ap=a[0],delta_by_ap=d[0],paired_95=np.quantile(d[1:601],(.025,.975),axis=0),fold_pp=d[601:606],
                ref_per_class=np.asarray(ref['per_class']).mean(1),add_per_class=np.asarray(alt['per_class']).mean(1),
                strict_new=(new&~old).sum(0),strict_lost=(old&~new).sum(0),strict_base=old.sum(0),unchanged_C3=True,exact_ref_images=600)
        put(OUT/'metrics.json',dict(outcome='FORMAL_COMPLETE',scope='H600 fixed P2E2/P13E2 S0',shared_h600=True,
            data=RAW_SHA,frozen_plan_sha=sha(OUT/'frozen-plan.json'),replayed_bank_sha=sha(p),report=result_data))
        result.update(status='FORMAL_COMPLETE',metrics_sha256=sha(OUT/'metrics.json'))
    except BaseException as e:
        result['error']=repr(e)
        raise
    finally:
        result.update(cpu_s=time.process_time(),wall_s=time.monotonic()-start,peak_rss_bytes=rss(),extra_output_disk_bytes=disk()-disk_before)
        put(OUT/'complete.json',result)

if __name__=='__main__':
    go()

