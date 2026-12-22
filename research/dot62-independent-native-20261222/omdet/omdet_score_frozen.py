"""Post-seal OmDet blind H600 CPU exact A +2, same frozen 27-stream replay as OWL."""
import ctypes, gzip, hashlib, json, math, os, resource, runpy, select, sys, tempfile, time
from pathlib import Path
ROOT=Path.home()/'projects/mmd';RR=ROOT/'runs/research';D=Path(__file__).resolve().parent
BANK=Path.home()/'.local/share/mmd-q-ssd-20261221/omdet-native-20261222a/h600-stock/native.json.gz'
RECEIPT=D/'complete.json'
P=RR/'dot62-v8-initpair-20261221a';P1=RR/'dot62-h2x-depth-ordinal-p1-20261221a'
sys.path.insert(0,str(P));import score_pair as R
N=R.need
N(Path(sys.executable)==Path.home()/'miniconda3/envs/fusion/bin/python' and os.getenv('CUDA_VISIBLE_DEVICES')=='' and 'torch' not in sys.modules,'CPU exact scorer entry')
R.pin(P/'score_pair.py','6121ec3bc64e1363914b0412393fb01bf7b01dd65328b6055f374f3cd6313d9f')
def run(smoke):
    M=R.mod(R.pin(R.AS/'run_a.py','3cd89c4903d8913085bd51a3536c1acbd333911ea7490a941a48628e75740367'),'omdet_exact')
    permit=R.rd(R.pin(R.AS/'permit.json','ad49ce803d4d650c6b7c9fa79d1ea62c312a8f8f50f09ca52f19c51d4857b449'))
    v=R.pin(R.AS/'compat.json',permit['compat_sha256'])
    view=Path(tempfile.mkdtemp(prefix='frozen-score-import-',dir=D));(view/'compat').mkdir();(view/'compat.json').write_bytes(v.read_bytes())
    for name,info in R.rd(v)['objects'].items():
        src=R.AS/'compat'/name
        N(src.is_symlink() and src.resolve()==Path(info['origin']),'frozen compatibility link')
        (view/'compat'/name).symlink_to(src.resolve())
    M.THIS=view;M.select_overlay(permit)
    for p,h in M.SOURCE_PINS.items():R.pin(p,h)
    sys.path[:0]=[str(ROOT),str(M.LB)]
    import numpy as np
    import e05_competition_eval as E
    o=D/('smoke' if smoke else 'score');o.mkdir(mode=0o700);(o/'numba-cache').mkdir();os.environ['NUMBA_CACHE_DIR']=str(o/'numba-cache')
    O=R.mod(M.CORE,'omdet_core');LF=R.mod(M.LB/'e6_mature_replay.py','e6_mature_replay');BF=R.mod(M.LB/'lb_frozen_mature_replay.py','lb_frozen_mature_replay')
    l,_=LF.bank(O);b=BF.swb(O);ix=O.labels.index('C3');stems=O.stems
    h2=R.gz(R.pin(M.H2/'h600/native.json.gz',M.SOURCE_PINS[M.H2/'h600/native.json.gz']))
    h2={s:O.nms([q for q in a if q.confidence>=.001],.70) for s,a in O.E.unpack({s:h2[s]['id']+h2[s]['hflip'] for s in stems}).items()}
    if smoke:
        cold=R.rd(D/'cpu-real4.private.json')
        N(len(cold)==4 and all(len(r)==7 for q in cold.values() for r in q), 'actual accepted CPU native probe')
        inv_sha=R.sha(D/'cpu-real4.private.json')
        native=O.E.unpack({k:[r[:6] for r in v] for k,v in cold.items()})
    else:
        # Require released R5 receipt before any true evaluation, never use a partial bank.
        Q=ROOT/'runs/ops/training-queue/state.json'
        qry=[t for t in R.rd(Q)['tasks'] if t['spec']['id']=='dot62-omdet-native-20261222a-h600']
        N(len(qry)==1 and qry[0]['status']=='done' and qry[0]['task_outcome']=='COMPLETED' and
          qry[0]['release_proof']['safe'] and qry[0]['release_proof']['kernel_gpu_lock']['safe'] and
          qry[0]['formal_terminal']['kind']=='fresh' and qry[0]['formal_terminal']['path']==str(RECEIPT) and
          qry[0]['formal_terminal']['sha256']==R.sha(RECEIPT),'R5 native seal/physical release')
        meta=R.rd(RECEIPT)
        N(meta['outcome']=='OMDET_TURBO_OFFICIAL_H600_BLIND' and meta['images']==600 and meta['labels_read'] is False and meta['training'] is False and meta['native_view']=='id','official blind OmDet seal first')
        N(meta['weight_sha256']=='439d1575d7e237ad565ed6969ea2a2dfcedf2086155e9ca3ac96cd6180a48cfd','exact published model pin')
        inv_sha=meta['raw_sha256'];z=R.gz(R.pin(BANK,inv_sha))
        N(set(z)==set(stems),'blind sample identity')
        for s in stems:
            N(len(z[s])<=900 and all(len(q)==6 and type(q[0]) is int and 0<=q[0]<12 and
                all(math.isfinite(t) for t in q[1:]) and .30<=q[5]<=1 and q[3]>0 and q[4]>0 for q in z[s]),'valid official rows')
        native=O.E.unpack(z)
    N('torch' not in sys.modules,'evaluation cannot load model')
    def row(v):return [[c.category,*c.xywh,c.confidence] for c in v]
    inv={}
    for p in R.P:
        O.switch(p)
        def selected(s,new):
            chunks=[v[s] for _,v,_ in O.streams]+[l[s],b[s]];chunks[ix]=h2[s]
            if new:chunks.append(native[s])
            return row(O.compose(chunks,s,'REF')['REF'])
        known=R.gz(R.pin(R.A/f'{p}-noGT.json.gz',R.P[p]))
        with BF.append(O,np,2):
            N(len(O.ww)==27 and O.ww[ix]==4 and abs(float(O.ww.sum())-(46.5 if p=='P13E2' else 42.5))<1e-12,'frozen A')
            for s in stems[:4]:
                a,z=selected(s,False),known[s]
                N(len(a)==len(z) and all(x[0]==y[0] and np.allclose(x[1:],y[1:],rtol=0,atol=1e-10) for x,y in zip(a,z)),'exact A reference')
        if smoke:continue
        with BF.append(O,np,3):
            N(len(O.ww)==28 and O.ww[-1]==2 and abs(float(O.ww.sum())-(48.5 if p=='P13E2' else 44.5))<1e-12,'append fixed ×2')
            pred={}
            for i,s in enumerate(stems[:4] if smoke else stems):
                pred[s]=selected(s,True)
                if (i+1)%100==0:print(p,'blind append rows',i+1,flush=True)
            f=p+'-omdet-noGT.json.gz';inv[f]=R.emit(o/f,pred)
    if smoke:
        R.emit(o/'complete.json',dict(outcome='EXACT_NEW_A_OMDET_FIRST4_NO_GT',A_streams=27,real_B700_native_rows=sum(map(len,native.values())),H600_baseline_rows_validated_per_pool=4,H600_labels_read=False));return
    f='single-omdet-noGT.json.gz';inv[f]=R.emit(o/f,{s:row(E.top_predictions(native[s])) for s in stems})
    seal=R.emit(o/'before-labels.json',dict(origin=inv_sha,source='OmDet-Turbo language-conditioned native decoder frozen 600 native bank',assets=inv,labels_read=False,weights=[42.5,46.5],omdet_append=2))
    EA=R.mod(R.pin(RR/'e4-independent-set-20261219a-r2/source/e4_assets.py','4cef65d4c5d34270ddc2af7c3b1251e5fff5ec7bd0b4f004d265f78fb9f035ff'),'omdet_ea')
    BA=R.mod(R.pin(RR/'astra-fusion-round3-b1-20261219a-source/b1.py','d637feab87546d53d85e8675ef9c1684f1afbe21e1695292d8cc03eada335c4f'),'omdet_ba')
    spec,ro=EA.canonical();N(set(ro)==set(stems),'same H600')
    group,novel=EA.subgroup_inputs(spec,stems);gt=BA.truth_from_spec(EA,spec,stems,E);w,n=BA.get_weights(E,np,group,stems,novel,gt)
    N(sum(map(len,gt.values()))==4028 and len(novel)==145,'frozen evaluation axes')
    t=time.monotonic()
    def beat():
        j=resource.getrusage(resource.RUSAGE_SELF);return dict(cpu_s=j.ru_utime+j.ru_stime,postseal_wall_s=time.monotonic()-t,peak_rss_bytes=j.ru_maxrss*1024)
    def ev(p):
        f=p+'-omdet-noGT.json.gz';z=BA.assess(E,np,gt,R.gz(R.pin(o/f,inv[f])),stems,w,n,beat,official=True)
        h=o/(p+'-omdet.npz')
        with h.open('xb') as j:np.savez_compressed(j,stems=stems,**{k:z[k] for k in ('ap','winners','per_class')})
        return z,R.sha(h)
    saved=R.rd(R.pin(P1/'score/complete.json','57c5ef13772c3e115b3068a7ee2d846e0d726420ac3189644997cf42f0180f02'))
    oldl=R.rd(R.pin(RR/'dot62-blank-search-20261221/mature-ledger.json','e2a874cf29fcca6dacbf60ea5ababa9890f15ead22a408250c5a077abee897a6'))
    N([(v['s'],v['i']) for v in oldl]==[(s,i) for s in stems for i in range(len(gt[s]))] and
       all(v['c']==E.CLASSES[gt[v['s']][v['i']].category] and np.allclose(v['bbox'],gt[v['s']][v['i']].xywh,rtol=0,atol=1e-12) for v in oldl),
       'old 27 GT identity')
    source=np.array([max((E.iou(g.xyxy,x.xyxy) for x in native[s] if x.category==g.category),default=0.) for s in stems for g in gt[s]])
    cats=np.array([g.category for s in stems for g in gt[s]])
    scene=np.array([str(group[s][0]) for s in stems for g in gt[s]])
    def count(q):return dict(gt=int(q.sum()),scenes=len(set(scene[q])),by_class=dict(zip(E.CLASSES,np.bincount(cats[q],minlength=12).tolist())))
    scores={};arr={}
    for p in R.P:
        x=p+'-E10.npz'
        with np.load(R.pin(P1/'score'/x,saved['pinned_asset_arrays'][x]),allow_pickle=False) as g:
            N(g['stems'].tolist()==stems,'archival A scores')
            old={k:g[k] for k in ('ap','winners','per_class')}
        fixed=np.asarray([z[p]['wins'] for z in oldl],bool)
        N(np.array_equal(fixed,old['winners']>=0),'old raw-ledger exact official own pool')
        anymax=np.asarray([z[p]['any'] for z in oldl]);samemax=np.asarray([z[p]['same'] for z in oldl])
        new,arr[p]=ev(p)
        ds=R.paired(np,old,new);ds.update(novel_delta_pp=(new['ap'][606,:11]-old['ap'][606,:11]).tolist(),classes=dict(zip(E.CLASSES,(new['per_class']-old['per_class']).mean(1).tolist())))
        ds['source_geometry_and_realization']={}
        for i,k in enumerate(E.IOU_THRESHOLDS):
            gp=(old['winners'][:,i]<0)&(new['winners'][:,i]>=0);lp=(old['winners'][:,i]>=0)&(new['winners'][:,i]<0);sc=source>=k
            ds['source_geometry_and_realization'][str(k)]=dict(raw_exclusive_any_class_missing=count((anymax<k)&sc),raw_exclusive_same_class_missing=count((samemax<k)&sc),
                raw_and_final_gain=count((anymax<k)&sc&gp),strict_entirely_missing_box=count((anymax<.50)&sc),
                strict_localization_case=count((anymax>=.50)&(anymax<k)&sc),
                old_wrong_class_or_too_low_score=count((anymax>=k)&(samemax<k)&sc),
                actual_new_strict_missing_case=count((anymax<.50)&sc&gp),
                all_final_gain=count(gp),all_final_loss=count(lp))
        scores[p]=ds
    single,arr['single']=ev('single')
    R.emit(o/'complete.json',dict(outcome='OMDET_MODERN_FIXED_2_H600_COMPLETE',pred_seal=seal,omdet_native_sha=inv_sha,
        modern_streams_before=27,omdet_weight=2,reference='modern A: H2 E10 replacing C3; Swin L/B kept',pools=scores,
        single_pct=single['ap'][0,:11].tolist(),arrays=arr,compute=beat(),zero_gpu=True))
def wait_completed():
    state=ROOT/'runs/ops/training-queue/state.json'
    lib=ctypes.CDLL(None,use_errno=True);fd=lib.inotify_init1(os.O_NONBLOCK|os.O_CLOEXEC)
    N(fd>=0 and lib.inotify_add_watch(fd,os.fsencode(state.parent),0x8|0x80)>=0,'listen to the actual R5 state')
    stop=time.monotonic()+4*60*60
    try:
        while time.monotonic()<stop:
            seen=[r for r in R.rd(state)['tasks'] if r['spec']['id']=='dot62-omdet-native-20261222a-h600']
            N(len(seen)<=1,'ambiguous R5 task identity')
            if seen and seen[0]['status']=='done':return True
            if seen and seen[0]['status'] in ('failed','interrupted','blocked','skipped','cancelled'):
                print('No complete OmDet native bank; independent CPU score not started:',seen[0]['status'],flush=True)
                return False
            if select.select([fd],[],[],max(0,stop-time.monotonic()))[0]:
                while True:
                    try:os.read(fd,65536)
                    except BlockingIOError:break
        return False
    finally:os.close(fd)

if __name__=='__main__':
    args=sys.argv[1:]
    if args==['wait']:
        if wait_completed():run(False)
    elif args==['smoke']:run(True)
    elif not args:run(False)
    else:raise ValueError('unknown OmDet evaluation mode')
