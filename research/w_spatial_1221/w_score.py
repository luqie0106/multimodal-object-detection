"""W CPU results: exact #315 O and frozen A, each GPU arm independently scored."""
import ctypes,fcntl,gzip,json,math,os,resource,select,subprocess,sys,time,tempfile
from pathlib import Path
from collections import Counter
ROOT=Path.home()/'projects/mmd';RR=ROOT/'runs/research';D=Path(__file__).resolve().parent.parent;Q=ROOT/'runs/ops/training-queue/state.json'
PY=Path.home()/'miniconda3/envs/fusion/bin/python';P=RR/'dot62-v8-initpair-20261221a'
sys.path.insert(0,str(P))
import score_pair as R
N=R.need
P1=RR/'dot62-h2x-depth-ordinal-p1-20261221a'
ART=Path.home()/'.local/share/mmd-q-ssd-20261221'/'W-spatial-20261221'
ARMS=('W-T','W-S')
TASK={a:'dot62-h2-w-spatial-20261221a-'+a.lower() for a in ARMS}
OH='edc921c21759d71386ea548b19ca8b3e93e137b52ad9695d3c11213320345dd3'
CONTRACT='adb5ecc7'
F={'O':'ddff9823e2cbf893616398efac5288b5da8cda283948d3929978063ea94ab825','E10':'d1b09466a0a45869d58207b8bed6b16cdfb24825b40d18a2c9e20390d52906fc'}
MAN='eff91a912bd953f812860ab6747b2c83f575b08ac9cb68e9f9a83ef32db771aa'
N(Path.cwd()==ROOT and Path(sys.executable)==PY and Path(sys.prefix)==PY.parent.parent and os.getenv('CUDA_VISIBLE_DEVICES')=='','Fusion CPU scoring requires canonical interpreter')
R.pin(P/'score_pair.py','6121ec3bc64e1363914b0412393fb01bf7b01dd65328b6055f374f3cd6313d9f')
def wait(only=None):
    l=ctypes.CDLL(None,use_errno=True);fd=l.inotify_init1(os.O_CLOEXEC|os.O_NONBLOCK)
    N(fd>=0 and l.inotify_add_watch(fd,os.fsencode(Q.parent),0x8|0x80)>=0,'R5 inotify')
    try:
        while True:
            by={x['spec']['id']:x for x in R.rd(Q)['tasks']}; good={};failed={}
            for a in ((only,) if only else ARMS):
                key=TASK[a]
                if key not in by:continue
                x=by[key]
                if x['status']=='done':
                    f=D/a/'complete.json';s=x['formal_terminal']
                    N(x['task_outcome']=='COMPLETED' and x['release_proof']['safe'] and x['release_proof']['kernel_gpu_lock']['safe'] and not x.get('pid') and s['kind']=='fresh' and s['path']==str(f) and R.sha(f)==s['sha256'],'R5 result release proof')
                    good[a]=s['sha256']
                elif x['status'] in ('failed','interrupted','blocked','cancelled','skipped'):
                    failed[a]=x['status']
            if len(good)+len(failed)==(1 if only else 2):return good,failed
            if select.select([fd],[],[],1800)[0]:
                while True:
                    try:os.read(fd,65536)
                    except BlockingIOError:break
    finally:os.close(fd)
def main(receipts,failed,smoke=False):
    M=R.mod(R.pin(R.AS/'run_a.py','3cd89c4903d8913085bd51a3536c1acbd333911ea7490a941a48628e75740367'),'w_exact')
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
    o=D/('score-smoke' if smoke else ('score' if len(receipts)==2 else 'score-'+next(iter(receipts))))
    if not smoke and (o/'complete.json').exists():return
    if o.exists():o=o.with_name(o.name+'-retry-'+str(time.time_ns()))
    o.mkdir(mode=0o700);(o/'numba-cache').mkdir();os.environ['NUMBA_CACHE_DIR']=str(o/'numba-cache')
    O=R.mod(M.CORE,'w_core');LF=R.mod(M.LB/'e6_mature_replay.py','e6_mature_replay');BF=R.mod(M.LB/'lb_frozen_mature_replay.py','lb_frozen_mature_replay')
    l,_=LF.bank(O);b=BF.swb(O);idx=O.labels.index('C3');stems=O.stems
    def decoded(raw):
        N(len(raw)==600 and set(raw)==set(stems),'source H600 axes')
        before={s:raw[s]['id']+raw[s]['hflip'] for s in stems}
        N(all(set(x)=={'id','hflip'} and all(len(z)<=300 for z in x.values()) for x in raw.values()),'two views native cap mismatch')
        return {s:O.nms([q for q in v if q.confidence>=.001],.70) for s,v in O.E.unpack(before).items()}
    raw={'E10':R.gz(R.pin(M.H2/'h600/native.json.gz',M.SOURCE_PINS[M.H2/'h600/native.json.gz']))}
    old=decoded(raw['E10'])
    arms={}
    for a,h in receipts.items():
        q=R.rd(R.pin(D/a/'complete.json',h));p=ART/a/'h600'
        target=R.rd(ART/a/'checkpoints/step-8400/readback.json')['checkpoint_sha256']
        N(q['endpoint_sha256']==target and q['arm']==a and q['steps']==8400 and q['images']==600 and q['views']==['id','hflip'] and q['train_overlap']==0 and q['manifest_sha256']==MAN and q['contract']==CONTRACT and q['outcome']=='W_SPATIAL_H600_COMPLETE' and not q['labels_read'] and not q['trained_gt_transform_in_export'],'export identity')
        raw[a]=R.gz(R.pin(p/'native.json.gz',q['raw_sha256']));arms[a]=decoded(raw[a])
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
                cached_dir=D/('score-'+a)
                cached_receipt=cached_dir/'complete.json'
                if len(receipts)==2 and cached_receipt.exists():
                    q=R.rd(cached_receipt)
                    prev=R.rd(cached_dir/'before-labels.json')
                    N(q['blind_seal']==R.sha(cached_dir/'before-labels.json') and prev['native'][a]==receipts[a],'single-arm result identity')
                    pf=R.pin(cached_dir/f.name,prev['arrays'][f.name]);os.link(pf,f);sha[f.name]=R.sha(f)
                else:sha[f.name]=R.emit(f,{s:par(s,k) for s in stems})
                print('sealed fixed H2 x4',p,a,flush=True)
    for a,k in arms.items():
        f=o/('single-'+a+'-noGT.json.gz')
        sd=D/('score-'+a)
        if len(receipts)==2 and (sd/'complete.json').exists():
            prev=R.rd(sd/'before-labels.json');q=R.rd(sd/'complete.json')
            N(q['blind_seal']==R.sha(sd/'before-labels.json') and prev['native'][a]==receipts[a],'single arm result identity')
            pf=R.pin(sd/f.name,prev['arrays'][f.name]);os.link(pf,f);sha[f.name]=R.sha(f)
        else:sha[f.name]=R.emit(f,{s:rows(E.top_predictions(k[s])) for s in stems})
    if smoke:
        R.emit(o/'complete.json',dict(outcome='REAL_A_BOTH_POOLS_ROW_PARITY',stems_per_pool=2,no_h600_labels=True))
        return
    saved=R.rd(R.pin(P1/'score/complete.json','57c5ef13772c3e115b3068a7ee2d846e0d726420ac3189644997cf42f0180f02'))
    freeze=R.rd(R.pin(P1/'score/before-labels.json','418261e44597479f310217c45d0de2e2dbc3ffa5a9bad83bf122425058debbf3'))
    oq=R.rd(R.pin(P1/'O/complete.json',OH));raw['O']=R.gz(R.pin(P1/'O/h600/native.json.gz',oq['raw_sha256']))
    N(freeze['native']['O']==OH and freeze['labels_read'] is False and oq['endpoint_sha256']==F['O'] and oq['manifest_sha256']==MAN,'O historical identity')
    pre=R.emit(o/'before-labels.json',dict(native={'O':OH,**receipts},failed=failed,arrays=sha,labels_read=False,
        reused={k:saved['pinned_asset_arrays'][k] for k in [p+'-'+a+'.npz' for p in ['single',*R.P] for a in ('E10','O')]}))
    EA=R.mod(R.pin(RR/'e4-independent-set-20261219a-r2/source/e4_assets.py','4cef65d4c5d34270ddc2af7c3b1251e5fff5ec7bd0b4f004d265f78fb9f035ff'),'w_ea')
    BA=R.mod(R.pin(RR/'astra-fusion-round3-b1-20261219a-source/b1.py','d637feab87546d53d85e8675ef9c1684f1afbe21e1695292d8cc03eada335c4f'),'w_ba')
    spec,s0=EA.canonical();N(set(s0)==set(stems),'canonical H600 set')
    group,novel=EA.subgroup_inputs(spec,stems);gt=BA.truth_from_spec(EA,spec,stems,E);w,n=BA.get_weights(E,np,group,stems,novel,gt)
    axis=[(s,i) for s in stems for i in range(len(gt[s]))]
    cats=np.array([gt[s][i].category for s,i in axis]);scenes=np.array([str(group[s][0]) for s,i in axis]);newscene=np.array([s in novel for s,i in axis])
    N(len(axis)==4028 and len(novel)==145 and int(newscene.sum())==925,'no GT scope change')
    # Strict raw-input hole identity, already completed in an independent archive.
    raw_gap=RR/'dot62-blank-search-20261221/mature-ledger.json'
    zr=R.rd(R.pin(raw_gap,'e2a874cf29fcca6dacbf60ea5ababa9890f15ead22a408250c5a077abee897a6'))
    Z={(x['s'],x['i']):x for x in zr}
    N(set(Z)==set(axis) and all(Z[s,i]['c']==E.CLASSES[gt[s][i].category] and np.allclose(Z[s,i]['bbox'],gt[s][i].xywh,rtol=0,atol=1e-12) for s,i in axis),'archived original 27-stream raw-geometry axis')
    rawmax={p:np.array([Z[(s,i)][p]['any'] for s,i in axis]) for p in R.P}
    size=np.array([Z[(s,i)]['size1024'] for s,i in axis]); small=size < 32
    # E4 canonical COCO metadata below supplies actual dimensions; extension alone
    # isn't an image resolution. Use names from held-out source metadata.
    val=R.rd(R.pin(RR.parent/'data/mmd-r11-coco/val.json','0c57974a0a4e56f102a8da8deffcb10e99875bccddc73449291139133ade304d'))
    shp={Path(v['file_name']).stem:(int(v['width']),int(v['height'])) for v in val['images']}
    N(set(shp)==set(stems),'resolution axis')
    resolution={f'{w0}x{h0}':np.array([shp[s]==(w0,h0) for s,i in axis]) for w0,h0 in set(shp.values())}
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
        _,a=key.split('-',1);f=key+'-noGT.json.gz'
        sd=D/('score-'+a);receipt=sd/'complete.json'; dst=o/(key+'.npz')
        if len(receipts)==2 and receipt.exists():
            q=R.rd(receipt);prev=R.rd(sd/'before-labels.json')
            N(q['blind_seal']==R.sha(sd/'before-labels.json') and prev['native'][a]==receipts[a],'single arm result identity')
            pf=R.pin(sd/dst.name,q['pinned_asset_arrays'][dst.name]);os.link(pf,dst);hashes[dst.name]=R.sha(dst)
            with np.load(dst,allow_pickle=False) as z:
                N(z['stems'].tolist()==stems and z['winners'].shape==(4028,10),'prior array axes')
                return {k:z[k] for k in ('ap','winners','per_class')}
        return val(key,R.gz(R.pin(o/f,sha[f])))
    def one(y):
        return dict(mAP_pct=float(y['ap'][0,0]),by_iou_pct=y['ap'][0,1:11].tolist(),novel_pct=y['ap'][606,:11].tolist(),shared_pct=y['ap'][607,:11].tolist(),classes_pct=dict(zip(E.CLASSES,y['per_class'].mean(1).tolist())))
    def count(bits):
        return dict(gt=int(bits.sum()),scene_count=len(set(scenes[bits])),class_count=dict(zip(E.CLASSES,np.bincount(cats[bits],minlength=12).tolist())),novel_gt=int((bits&newscene).sum()))
    def diff(a,y):
        d=R.paired(np,a,y)
        g=(a['winners']<0)&(y['winners']>=0);l=(a['winners']>=0)&(y['winners']<0)
        d['new_lost_by_scene_class']={str(v):dict(gain=count(g[:,i]),lost=count(l[:,i])) for i,v in enumerate(E.IOU_THRESHOLDS)}
        # Report exact TP concentration; do not pretend nonlinear AP is additive
        # across scenes. Summaries preserve the frozen independent scene axis.
        def scene_concentration(added,lost):
            adds=Counter(scenes[added]);loses=Counter(scenes[lost])
            net=[adds[k]-loses[k] for k in adds.keys()|loses.keys()]
            return dict(net_positive_scenes=sum(n>0 for n in net),net_negative_scenes=sum(n<0 for n in net),
                        greatest_scene_net_gain=max([0,*net]),greatest_scene_net_loss=max([0,*(-n for n in net)]),
                        greatest_one_scene_add=max(adds.values(),default=0),
                        greatest_one_scene_loss=max(loses.values(),default=0))
        d['paired_scene_tp_concentration']={str(v):scene_concentration(g[:,i],l[:,i]) for i,v in enumerate(E.IOU_THRESHOLDS)}
        groups={'small':small,'other':~small,**resolution}
        d['gt_by_size_and_original_resolution']={k:{str(t):dict(gt=int(m.sum()),gain=int((m&g[:,i]).sum()),loss=int((m&l[:,i]).sum())) for i,t in enumerate(E.IOU_THRESHOLDS)} for k,m in groups.items()}
        d['delta_novel_pp']=(y['ap'][606,:11]-a['ap'][606,:11]).tolist()
        d['delta_shared_pp']=(y['ap'][607,:11]-a['ap'][607,:11]).tolist()
        d['delta_by_class_pp']=dict(zip(E.CLASSES,(y['per_class']-a['per_class']).mean(1).tolist()))
        return d
    def cached(p,a):
        name=p+'-'+a+'.npz';ptr=R.pin(P1/'score'/name,saved['pinned_asset_arrays'][name])
        with np.load(ptr,allow_pickle=False) as f:
            N(f['stems'].tolist()==stems and f['ap'].shape[0]==608 and f['winners'].shape==(4028,10) and f['per_class'].shape==(12,10),'reused axes mismatch')
            return {k:f[k] for k in ('ap','winners','per_class')}
    def score_diagnostics(bank):
        all_cover=[];duplicates={}
        for view in ('id','hflip'):
            dup=Counter()
            for s in stems:
                ts=gt[s];pred=bank[s][view]
                taken=set()
                # Explicit stable equal-score order uses raw row order, never sorts GT as a tiebreaker.
                for _,r in sorted(enumerate(pred),key=lambda x:-x[1][5]):
                    cls=int(r[0])
                    if float(r[5])<.10:break
                    z=E.Box(cls,tuple(r[1:5]),r[5]).xyxy
                    ok=[(E.iou(g.xyxy,z),i) for i,g in enumerate(ts) if g.category==cls]
                    elig=[(i,v) for v,i in ok if v>=.50 and i not in taken]
                    if elig:taken.add(max(elig,key=lambda x:x[1])[0]);dup['matched']+=1
                    elif any(v>=.50 for v,i in ok):dup['duplicate']+=1
                    dup['high_score_rows']+=1
            duplicates[view]={k:dup[k] for k in ('duplicate','matched','high_score_rows')}
        for s in stems:
            b=O.E.unpack({s:bank[s]['id']+bank[s]['hflip']})[s]
            all_cover.extend(max((E.iou(g.xyxy,z.xyxy) for z in b if z.category==g.category and z.confidence>=.001),default=0.) for g in gt[s])
        return np.array(all_cover),duplicates
    diag={a:score_diagnostics(q) for a,q in raw.items()}
    def diagnostic_comparisons(result):
        pairs=(('O','W-T'),('W-S','W-T'),('O','W-S'),('E10','W-T'),('E10','W-S'))
        rows={}
        for a,b in pairs:
            if not(a in diag and b in diag):continue
            z,v=diag[a][0],diag[b][0]
            fir,sec=result[a],result[b]
            rows[b+'-'+a]={}
            for n,h in enumerate(E.IOU_THRESHOLDS):
                g=(z<h)&(v>=h);l=(z>=h)&(v<h)
                adds=(fir['winners'][:,n]<0)&(sec['winners'][:,n]>=0)
                losses=(fir['winners'][:,n]>=0)&(sec['winners'][:,n]<0)
                holes={p:(v0<h) for p,v0 in rawmax.items()}
                both=np.logical_and.reduce(list(holes.values()))
                rows[b+'-'+a][str(h)]=dict(raw_added=count(g),raw_lost=count(l),raw_add_then_final_add=count(g&adds),raw_lost_then_final_lost=count(l&losses),
                    both_original_27_streams_no_any_geom=dict(total=count(both),raw_added=count(both&g),actual_added=count(both&adds),both=count(both&g&adds)),
                    per_pool_original_27_stream_no_any_geom={p:dict(total=count(mask),raw_added=count(mask&g),actual_added=count(mask&adds),both=count(mask&g&adds)) for p,mask in holes.items()})
        return rows
    def report(p,result):
        pairs=(('O','W-T'),('W-S','W-T'),('O','W-S'),('E10','W-T'),('E10','W-S'))
        def residual(a,b):
            z=diff(result[a],result[b]); x=z['delta_by_class_pp']; k=max(x,key=x.get)
            z['without_lamp_contribution_pp']=sum(v for q,v in x.items() if q!='light')/12
            z['without_largest_class_contribution_pp']=sum(v for q,v in x.items() if q!=k)/12
            z['largest_class']=k
            return z
        return dict(scores={a:one(y) for a,y in result.items()},
                    contrasts={b+'-'+a:residual(a,b) for a,b in pairs if a in result and b in result},
                    raw_to_final=diagnostic_comparisons(result))
    native={**{a:cached('single',a) for a in ('E10','O')},**{a:assess('single-'+a) for a in arms}}
    results={};comparables={}
    for p in R.P:
        z=cached(p,'E10')
        with np.load(R.pin(R.A/f'{p}-paired.npz',R.L[p]),allow_pickle=False) as f:
            N(f['stems'].tolist()==stems and np.max(abs(f['ap']-z['ap'][:606]))<1e-8 and np.array_equal(f['winners']>=0,z['winners']>=0),'A cached score parity')
        comparables[p]={'E10':z,'O':cached(p,'O'),**{a:assess(p+'-'+a) for a in arms}}
        results[p]=report(p,comparables[p])
    overlap={}
    for a,b in (('O','W-T'),('W-S','W-T'),('O','W-S'),('E10','W-T')):
        if a not in native or b not in native:continue
        aa,bb=(comparables['P2E2'][k] for k in (a,b))
        cc,dd=(comparables['P13E2'][k] for k in (a,b))
        g=(aa['winners']<0)&(bb['winners']>=0)&(cc['winners']<0)&(dd['winners']>=0)
        l=(aa['winners']>=0)&(bb['winners']<0)&(cc['winners']>=0)&(dd['winners']<0)
        overlap[b+'-'+a]={str(v):dict(gain=count(g[:,i]),loss=count(l[:,i])) for i,v in enumerate(E.IOU_THRESHOLDS)}
    R.emit(o/'complete.json',dict(outcome='W_CPU_DUAL_COMPLETE' if len(arms)==2 else 'W_CPU_DUAL_PARTIAL',
        native=report('single',native),pools=results,both_pools_same_gt=overlap,native_high_score_duplicate_rows={a:v[1] for a,v in diag.items()},missing=failed,zero_gpu=True,test1000=False,
        thresholds=list(E.IOU_THRESHOLDS),A_same_slot_h2_weight=4,pinned_asset_arrays=hashes,blind_seal=pre,resources=beat()))

def score_waiter():
    # This owner waits on actual R5 events but never loads the scoring banks.
    # Each child releases NumPy / Numba / native pool memory on exit.
    with (D/'score-worker.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        bad={}
        for arm in ARMS:
            try:
                bank,failure=wait(arm)
                bad.update(failure)
                if bank:
                    r=subprocess.run([str(PY),'-Bu',__file__,'worker',arm],check=False)
                    if r.returncode:
                        bad[arm]='score_worker_exit_'+str(r.returncode)
            except Exception as e:
                import traceback
                traceback.print_exc()
                bad[arm]=str(e)
        if bad:R.emit(D/('score-errors-'+str(time.time_ns())+'.json'),bad)
        bank,failure=wait()
        if len(bank)==2:
            if set(bad):
                # Explicitly retain partial per-arm outputs. A failing scorer does not silently redo the experiment.
                return 1
            return subprocess.run([str(PY),'-Bu',__file__,'worker','paired'],check=False).returncode
        if not bank:R.emit(D/'no-score.json',dict(outcome='NO_FORMAL_H600_BANKS',failures=failure))
        return int(bool(bad))

if __name__=='__main__':
    cmd=sys.argv[1:]
    if cmd==['smoke']:main({}, {}, True)
    elif cmd==[]:sys.exit(score_waiter())
    elif len(cmd)==2 and cmd[0]=='worker' and cmd[1] in (*ARMS,'paired'):
        bank,bad=wait(None if cmd[1]=='paired' else cmd[1])
        N(len(bank)==(2 if cmd[1]=='paired' else 1),'no complete score banks for worker')
        main(bank,bad)
    else:raise ValueError('W scoring mode')
