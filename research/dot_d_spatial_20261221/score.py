"""D no-GPU paired scoring. Replace A's H2×4 in its exact mature same slot."""
import ctypes,fcntl,gzip,json,math,os,resource,select,sys,time,tempfile
from pathlib import Path
ROOT=Path.home()/'projects/mmd';RR=ROOT/'runs/research';D=Path(__file__).resolve().parent.parent;Q=ROOT/'runs/ops/training-queue/state.json'
PY=Path.home()/'miniconda3/envs/fusion/bin/python';P=RR/'dot62-v8-initpair-20261221a'
sys.path.insert(0,str(P))
import score_pair as R
N=R.need
F={'O':'ddff9823e2cbf893616398efac5288b5da8cda283948d3929978063ea94ab825','E10':'d1b09466a0a45869d58207b8bed6b16cdfb24825b40d18a2c9e20390d52906fc'}
MAN='eff91a912bd953f812860ab6747b2c83f575b08ac9cb68e9f9a83ef32db771aa'
P1=RR/'dot62-h2x-depth-ordinal-p1-20261221a'
O_SHA='54476bc29c3b0c0f9c0b94115a03212eb41e95d092b3bee97b801ed881db1081'
ARM_ID={'T':'dot62-h2-d-spatial-20261221a-d-t','S':'dot62-h2-d-spatial-20261221a-d-s'}
N(Path.cwd()==ROOT and Path(sys.executable)==PY and Path(sys.prefix)==PY.parent.parent and os.getenv('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0)=={6},'Fusion CPU scoring requires canonical interpreter and CPU6')
R.pin(P/'score_pair.py','6121ec3bc64e1363914b0412393fb01bf7b01dd65328b6055f374f3cd6313d9f')
def receipts(wait=False):
    lib=ctypes.CDLL(None,use_errno=True)
    fd=lib.inotify_init1(os.O_CLOEXEC|os.O_NONBLOCK) if wait else None
    if wait:N(fd>=0 and lib.inotify_add_watch(fd,os.fsencode(Q.parent),0x8|0x80)>=0,'R5 inotify')
    try:
        while True:
            by={x['spec']['id']:x for x in R.rd(Q)['tasks']}
            good={};failed={}
            for a,ident in ARM_ID.items():
                x=by.get(ident)
                if x is None:
                    failed[a]='not admitted'
                elif x['status']=='done':
                    f=D/'formal'/('D-'+a)/'complete.json';r=x['formal_terminal']
                    N(x['task_outcome']=='COMPLETED' and x['release_proof']['safe'] and x['release_proof']['kernel_gpu_lock']['safe'] and not x.get('pid') and r['kind']=='fresh' and r['path']==str(f) and R.sha(f)==r['sha256'],'R5 result release proof')
                    good[a]=r['sha256']
                elif x['status'] in ('failed','interrupted','blocked','cancelled','skipped','paused'):
                    failed[a]=x['status']
            if not wait or len(good)+len(failed)==2:
                N(bool(good),'No authorized, finished D H600 bank')
                return good,failed
            if select.select([fd],[],[],1800)[0]:
                while True:
                    try:os.read(fd,65536)
                    except BlockingIOError:break
    finally:
        if fd is not None:os.close(fd)
def main(receipts,failed,smoke=False):
    M=R.mod(R.pin(R.AS/'run_a.py','3cd89c4903d8913085bd51a3536c1acbd333911ea7490a941a48628e75740367'),'d_spatial_exact')
    pin=R.rd(R.pin(R.AS/'permit.json','ad49ce803d4d650c6b7c9fa79d1ea62c312a8f8f50f09ca52f19c51d4857b449'))
    # Match the old scoring ABI exactly. Recreate only verified objects in a private
    # view; a stray shared __pycache__ is left untouched and never imported.
    v=R.pin(R.AS/'compat.json',pin['compat_sha256'])
    view=Path(tempfile.mkdtemp(prefix='frozen-score-import-',dir=D))
    (view/'compat').mkdir()
    (view/'compat.json').write_bytes(v.read_bytes())
    for name,info in R.rd(v)['objects'].items():
        src=R.AS/'compat'/name
        N(src.is_symlink() and src.resolve()==Path(info['origin']), 'frozen package target')
        (view/'compat'/name).symlink_to(src.resolve())
    M.THIS=view
    M.select_overlay(pin)
    for p,h in M.SOURCE_PINS.items():R.pin(p,h)
    sys.path[:0]=[str(ROOT),str(M.LB)]
    import numpy as np
    import e05_competition_eval as E
    o=D/('score-smoke' if smoke else ('score' if not (D/'score').exists() else 'score-'+str(time.time_ns())))
    o.mkdir(mode=0o700);(o/'numba-cache').mkdir();os.environ['NUMBA_CACHE_DIR']=str(o/'numba-cache')
    O=R.mod(M.CORE,'d_spatial_core');LF=R.mod(M.LB/'e6_mature_replay.py','e6_mature_replay');BF=R.mod(M.LB/'lb_frozen_mature_replay.py','lb_frozen_mature_replay')
    l,_=LF.bank(O);b=BF.swb(O);idx=O.labels.index('C3');stems=O.stems
    def decoded(raw):
        N(len(raw)==600 and set(raw)==set(stems),'source H600 axes')
        before={s:raw[s]['id']+raw[s]['hflip'] for s in stems}
        N(all(set(x)=={'id','hflip'} and all(len(z)<=300 for z in x.values()) for x in raw.values()),'two views native cap mismatch')
        return {s:O.nms([q for q in v if q.confidence>=.001],.70) for s,v in O.E.unpack(before).items()}
    old=decoded(R.gz(R.pin(M.H2/'h600/native.json.gz',M.SOURCE_PINS[M.H2/'h600/native.json.gz'])))
    arms={}
    if not smoke:
        op=P1/'O';q=R.rd(op/'complete.json')
        N(q['endpoint_sha256']==F['O'] and q['raw_sha256']==O_SHA and q['steps']==8400 and q['images']==600 and q['views']==['id','hflip'] and q['manifest_sha256']==MAN,'ordinary E12 identity')
        arms['O']=decoded(R.gz(R.pin(op/'h600/native.json.gz',O_SHA)))
    for a,h in receipts.items():
        d=D/'formal'/('D-'+a);q=R.rd(R.pin(d/'complete.json',h));p=d/'h600'
        proof=R.rd(d/'checkpoints/step-8400/verified.json')
        N(q['outcome']=='D_SPATIAL_NATIVE_H600_COMPLETE' and q['arm']=='D-'+a and q['step']==8400 and q['images']==600 and q['views']==['id','hflip'] and q['manifest_sha256']==MAN and q['frozen_base_parent_sha256']==F['E10'] and [q['main_sha'],q['detail_sha']]==proof['sha'] and q['labels_read'] is False and q['test1000'] is False,'D export/custody identity')
        arms[a]=decoded(R.gz(R.pin(p/'native.json.gz',q['raw_sha256'])))
    base={p:R.gz(R.pin(R.A/f'{p}-noGT.json.gz',h)) for p,h in R.P.items()}
    rows=lambda xs:[[int(q.category),*map(float,q.xywh),float(q.confidence)] for q in xs]
    sha={}
    for p in R.P:
        O.switch(p)
        with BF.append(O,np,2):
            N(len(O.ww)==27 and O.ww[idx]==4 and abs(O.ww.sum()-(46.5 if p=='P13E2' else 42.5))<1e-12,'A baseline weights')
            def par(s,k):
                xs=[v[s] for _,v,_ in O.streams]+[l[s],b[s]];xs[idx]=k[s]
                return rows(O.compose(xs,s,'REF')['REF'])
            for s in (stems[:2] if smoke else stems):
                r=par(s,old);z=base[p][s]
                N(len(r)==len(z) and all(x[0]==y[0] and np.allclose(x[1:],y[1:],rtol=0,atol=1e-10) for x,y in zip(r,z)),'archived A row parity')
            if smoke:continue
            for a,k in arms.items():
                f=o/(p+'-'+a+'-noGT.json.gz')
                sha[f.name]=R.emit(f,{s:par(s,k) for s in stems})
                print('sealed fixed H2 x4',p,a,flush=True)
    for a,k in arms.items():
        f=o/('single-'+a+'-noGT.json.gz')
        sha[f.name]=R.emit(f,{s:rows(E.top_predictions(k[s])) for s in stems})
    if smoke:
        R.emit(o/'complete.json',dict(outcome='REAL_A_BOTH_POOLS_ROW_PARITY',stems_per_pool=2,no_h600_labels=True))
        return
    pre=R.emit(o/'before-labels.json',dict(native=receipts,failed=failed,arrays=sha,labels_read=False))
    EA=R.mod(R.pin(RR/'e4-independent-set-20261219a-r2/source/e4_assets.py','4cef65d4c5d34270ddc2af7c3b1251e5fff5ec7bd0b4f004d265f78fb9f035ff'),'d_spatial_ea')
    BA=R.mod(R.pin(RR/'astra-fusion-round3-b1-20261219a-source/b1.py','d637feab87546d53d85e8675ef9c1684f1afbe21e1695292d8cc03eada335c4f'),'d_spatial_ba')
    spec,s0=EA.canonical();N(set(s0)==set(stems),'canonical H600 set')
    group,novel=EA.subgroup_inputs(spec,stems);gt=BA.truth_from_spec(EA,spec,stems,E);w,n=BA.get_weights(E,np,group,stems,novel,gt)
    axis=[(s,i) for s in stems for i in range(len(gt[s]))]
    cats=np.array([gt[s][i].category for s,i in axis]);scenes=np.array([str(group[s][0]) for s,i in axis]);newscene=np.array([s in novel for s,i in axis])
    N(len(axis)==4028 and len(novel)==145 and int(newscene.sum())==925,'no GT scope change')
    t=time.monotonic()
    def beat():
        N('torch' not in sys.modules,'no detector imports permitted')
        j=resource.getrusage(resource.RUSAGE_SELF)
        return dict(cpu_s=j.ru_utime+j.ru_stime,wall_s=time.monotonic()-t,peak_rss_bytes=j.ru_maxrss*1024)
    hashes={}
    def val(key,data):
        y=BA.assess(E,np,gt,data,stems,w,n,beat,official=True);f=o/(key+'.npz')
        with f.open('xb') as hh:np.savez_compressed(hh,stems=stems,**{k:y[k] for k in ('ap','winners','per_class')});hh.flush();os.fsync(hh.fileno())
        hashes[f.name]=R.sha(f);return y
    def assess(key):
        f=key+'-noGT.json.gz'
        return val(key,R.gz(R.pin(o/f,sha[f])))
    def one(y):
        return dict(mAP_pct=float(y['ap'][0,0]),by_iou_pct=y['ap'][0,1:11].tolist(),novel_pct=y['ap'][606,:11].tolist(),classes_pct=dict(zip(E.CLASSES,y['per_class'].mean(1).tolist())))
    def count(bits):
        return dict(gt=int(bits.sum()),scene_count=len(set(scenes[bits])),class_count=dict(zip(E.CLASSES,np.bincount(cats[bits],minlength=12).tolist())),novel_gt=int((bits&newscene).sum()))
    def diff(a,y):
        d=R.paired(np,a,y)
        g=(a['winners']<0)&(y['winners']>=0);l=(a['winners']>=0)&(y['winners']<0)
        d['new_lost_by_scene_class']={str(v):dict(gain=count(g[:,i]),lost=count(l[:,i])) for i,v in enumerate(E.IOU_THRESHOLDS)}
        d['delta_novel_pp']=(y['ap'][606,:11]-a['ap'][606,:11]).tolist()
        per=(y['per_class']-a['per_class']).mean(1)
        i=int(np.argmax(np.abs(per))); light=list(E.CLASSES).index('light')
        d['delta_by_class_pp']=dict(zip(E.CLASSES,per.tolist()))
        d['without_light_contribution_on_12_class_scale_pp']=float(np.delete(per,light).sum()/12)
        d['without_dominant_class_on_12_class_scale_pp']=float(np.delete(per,i).sum()/12)
        d['dominant_class']=E.CLASSES[i]
        return d
    def report(result):
        return dict(scores={a:one(y) for a,y in result.items()},contrasts={b+'-'+a:diff(result[a],result[b]) for a,b in [('O','T'),('S','T'),('O','S'),('E10','T'),('E10','S'),('E10','O')] if a in result and b in result})
    old_single=val('single-E10',{s:rows(E.top_predictions(old[s])) for s in stems})
    native={'E10':old_single,**{a:assess('single-'+a) for a in arms}}
    results={};match={}
    for p in R.P:
        z=val(p+'-E10',base[p])
        with np.load(R.pin(R.A/f'{p}-paired.npz',R.L[p]),allow_pickle=False) as f:
            N(f['stems'].tolist()==stems and np.max(abs(f['ap']-z['ap'][:606]))<1e-8 and np.array_equal(f['winners']>=0,z['winners']>=0),'A score parity')
        group={'E10':z,**{a:assess(p+'-'+a) for a in arms}}
        results[p]=report(group)
        match[p]={a:y['winners']>=0 for a,y in group.items()}
    ps=list(R.P);both={}
    for a,b in [('O','T'),('S','T'),('O','S'),('E10','T'),('E10','S'),('E10','O')]:
        if not (a in match[ps[0]] and b in match[ps[0]]):continue
        gains=[match[p][b]&~match[p][a] for p in ps]; losses=[match[p][a]&~match[p][b] for p in ps]
        both[b+'-'+a]=dict(gained_both=(gains[0]&gains[1]).sum(0).tolist(),lost_both=(losses[0]&losses[1]).sum(0).tolist())
    R.emit(o/'complete.json',dict(outcome='D_SPATIAL_CPU_DUAL_COMPLETE' if len(arms)==3 else 'D_SPATIAL_CPU_DUAL_PARTIAL',
        native=report(native),pools=results,exact_GT_joint_across_pools=both,missing=failed,zero_gpu=True,test1000=False,
        thresholds=list(E.IOU_THRESHOLDS),A_same_slot_h2_weight=4,pinned_asset_arrays=hashes,blind_seal=pre,resources=beat()))
if __name__=='__main__':
    mode=sys.argv[1] if len(sys.argv)==2 else ''
    if mode=='smoke':main({}, {}, True)
    elif mode in ('formal','wait'):
        good,bad=receipts(mode=='wait')
        with (ROOT/'runs/ops/cpu-sidecar-guard-20261217a/replay-heavy.lock').open('rb') as f:
            fcntl.flock(f,fcntl.LOCK_EX)
            main(good,bad)
    else:raise SystemExit('expect smoke/formal/wait; never enqueues')
