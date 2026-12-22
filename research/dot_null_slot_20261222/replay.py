"""CPU clean null-slot replay. Frozen REF entry, observational wrappers only.
Run via RUN.sh on TX; persists checked batches, never edits detection sources."""
import contextlib, collections, fcntl, gzip, hashlib, json, math, os, resource, struct, sys, tempfile, time, traceback
from pathlib import Path
H=Path.home();ROOT=H/'projects/mmd';RR=ROOT/'runs/research'
BASE=H/'.local/share/mmd-q-ssd-20261221'; OUT=BASE/'dot-null-slot-20261222'; START=time.monotonic()
assert Path.cwd()==ROOT and os.getenv('CUDA_VISIBLE_DEVICES')=='' and Path(sys.executable)==H/'miniconda3/envs/fusion/bin/python'
P=RR/'dot62-v8-initpair-20261221a';sys.path.insert(0,str(P));import score_pair as R
N=R.need;R.pin(P/'score_pair.py','6121ec3bc64e1363914b0412393fb01bf7b01dd65328b6055f374f3cd6313d9f')
def guard(event,args):
    if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
        s=os.fsdecode(args[0]).lower()
        if 'test1000' in s:raise PermissionError('outside H600')
sys.addaudithook(guard)
def beat():
    q=resource.getrusage(resource.RUSAGE_SELF);return {'cpu_s':q.ru_utime+q.ru_stime,'wall_s':time.monotonic()-START,'rss_peak_KiB':q.ru_maxrss}
def json_scalar(x):
    if type(x).__module__=='numpy' and hasattr(x,'item') and not getattr(x,'ndim',1):return x.item()
    raise TypeError(type(x))
def commit(p,doc):
    if p.exists():raise FileExistsError(str(p))
    b=json.dumps(doc,allow_nan=False,separators=(',',':'),default=json_scalar).encode();b=gzip.compress(b,1,mtime=0) if p.suffix=='.gz' else b
    t=p.with_suffix('.'+str(os.getpid())+'.part');f=t.open('xb')
    with f:f.write(b);f.flush();os.fsync(f.fileno())
    os.rename(t,p);return R.sha(p)
def read(p):return R.gz(p) if p.suffix=='.gz' else R.rd(p)
def rows(bs):return [[b.category,*b.xywh,b.confidence] for b in bs]
def key(b):return (b.category,*b.xywh)
def capture(O,pp,s):
    cap={};old={}
    def install(name,wrapper):
        old[name]=getattr(O,name);setattr(O,name,wrapper)
    def fuse(*a,**kw):
        cap['WBF']=old['fuse'](*a,**kw);return cap['WBF']
    def pool(*a,**kw):
        p,k=old['make_pool'](*a,**kw);cap['Pre200_plus_bypass']=p;return p,k
    def nms(*a,**kw):
        cap['RealCredit']=a[0];v=old['nms'](*a,**kw);cap['NMS']=v;return v
    for n,v in [('fuse',fuse),('make_pool',pool),('nms',nms)]:install(n,v)
    try:cap['Final']=O.compose(pp,s,'REF')['REF']
    finally:
        for n,v in old.items():setattr(O,n,v)
    return cap
def stagecmp(a,b):
    ka=[key(z) for z in a];kb=[key(z) for z in b];sa=set(ka);sb=set(kb)
    aa=dict(zip(ka,[v.confidence for v in a]));bb=dict(zip(kb,[v.confidence for v in b]))
    same=sa&sb
    # Key = exact (class,cx,cy,w,h). Record repeated identity count separately.
    # Compare confidence order within class on common distinct identities (stable native tie order).
    ar=sorted(a,key=lambda v:-v.confidence);br=sorted(b,key=lambda v:-v.confidence)
    rankchange=0
    for c in set(k[0] for k in same):
        xa=[key(v) for v in ar if v.category==c and key(v) in same]
        xb=[key(v) for v in br if v.category==c and key(v) in same]
        rankchange+=list(dict.fromkeys(xa))!=list(dict.fromkeys(xb))
    return {'A_rows':len(a),'null_rows':len(b),'A_duplicate_keys':len(a)-len(sa),'null_duplicate_keys':len(b)-len(sb),'geometry_added':len(sb-sa),'geometry_lost':len(sa-sb),'common_geometry':len(same),'confidence_changed':sum(aa[k]!=bb[k] for k in same),'images_different_ordered_geometry':int(ka!=kb),'within_image_class_rank_changes':rankchange}
def main():
    lock=open(ROOT/'runs/ops/cpu-sidecar-guard-20261217a/replay-heavy.lock','rb');fcntl.flock(lock,fcntl.LOCK_EX)
    M=R.mod(R.pin(R.AS/'run_a.py','3cd89c4903d8913085bd51a3536c1acbd333911ea7490a941a48628e75740367'),'nullslot_A')
    permit=R.rd(R.pin(R.AS/'permit.json','ad49ce803d4d650c6b7c9fa79d1ea62c312a8f8f50f09ca52f19c51d4857b449'))
    v=R.pin(R.AS/'compat.json',permit['compat_sha256'])
    view=Path(tempfile.mkdtemp(prefix='official-H600-view-'));(view/'compat').mkdir();(view/'compat.json').write_bytes(v.read_bytes())
    for name,info in R.rd(v)['objects'].items():
        src=R.AS/'compat'/name;N(src.is_symlink() and src.resolve()==Path(info['origin']),'bad pinned link');(view/'compat'/name).symlink_to(src.resolve())
    M.THIS=view;M.select_overlay(permit)
    for p,h in M.SOURCE_PINS.items():R.pin(p,h)
    sys.path[:0]=[str(ROOT),str(M.LB)]
    import numpy as np
    import e05_competition_eval as E
    O=R.mod(M.CORE,'nullslot_core');LF=R.mod(M.LB/'e6_mature_replay.py','e6_mature_replay');BF=R.mod(M.LB/'lb_frozen_mature_replay.py','lb_frozen_mature_replay')
    l,_=LF.bank(O);b=BF.swb(O);ix=O.labels.index('C3');stems=O.stems
    raw=R.gz(R.pin(M.H2/'h600/native.json.gz',M.SOURCE_PINS[M.H2/'h600/native.json.gz']))
    h2=O.E.unpack({s:raw[s]['id']+raw[s]['hflip'] for s in stems});del raw
    h2={s:O.nms([y for y in xx if y.confidence>=.001],.70) for s,xx in h2.items()}
    pproof={};stages={};stat={};nullpred={};basepred={}
    for p in ('P2E2','P13E2'):
        O.switch(p);known=R.gz(R.pin(R.A/f'{p}-noGT.json.gz',R.P[p]));basepred[p]=known;nullpred[p]={}
        weights={};ag={};maxdiff=0;exact=0;batchseal={}
        for i in range(0,len(stems),20):
            part=OUT/'private'/f'{p}-{i:03}.json.gz';seal=part.with_suffix('.sha')
            if not seal.exists():
                if part.exists():raise RuntimeError(f'unsealed batch, inspect {part}')
                batch=[];rg=collections.defaultdict(collections.Counter);dmax=0.0;ne=0
                for s in stems[i:i+20]:
                    chunks=[v[s] for _,v,_ in O.streams]+[l[s],b[s]];chunks[ix]=h2[s]
                    with BF.append(O,np,2):
                        weights['A']=O.ww.tolist();N(len(chunks)==len(O.ww)==27 and O.ww[ix]==4,'A source ids')
                        ref=capture(O,chunks,s)
                    x=np.asarray(rows(ref['Final']));y=np.asarray(known[s]);N(x.shape==y.shape and np.allclose(x,y,rtol=0,atol=1e-10),'canonical A mismatch '+p+' '+s)
                    dmax=max(dmax,float(np.max(abs(x-y),initial=0.0)));ne+=int(np.array_equal(x,y))
                    with BF.append(O,np,3):
                        weights['null']=O.ww.tolist();N(len(chunks)+1==len(O.ww)==28 and O.ww[-1]==2,'null slot not registered')
                        null=capture(O,[*chunks,[]],s)
                    for st in ref:rg[st].update(stagecmp(ref[st],null[st]))
                    batch.append([s,rows(null['Final'])])
                bh=commit(part,{'batch':batch,'stages':rg,'maxdiff':dmax,'exact':ne,'weights':weights})
                commit(seal,{'sha256':bh,'script_sha256':R.sha(Path(__file__))})
            sig=read(seal);N(sig['script_sha256']==R.sha(Path(__file__)),'checkpoint script identity');q=read(R.pin(part,sig['sha256']));batchseal[part.name]=sig['sha256']
            weights=q['weights'];maxdiff=max(maxdiff,q['maxdiff']);exact+=q['exact']
            for st,z in q['stages'].items():ag.setdefault(st,collections.Counter()).update(z)
            nullpred[p].update(q['batch'])
            if (i+20)%100==0:print('replayed',p,i+20,beat(),flush=True)
        N(set(nullpred[p])==set(known)==set(stems) and weights['null'][:-1]==weights['A'],'identity changed')
        pproof[p]={'images':len(stems),'exact_A_images':exact,'max_A_row_error':maxdiff,'slot_weights':weights,'null_native_rows':0,'batches':batchseal}
        stages[p]=ag
    a=OUT/'before-labels.json'
    if not a.exists():commit(a,{'predictions':pproof,'stages':stages,'labels_read_for_scoring':False})
    EA=R.mod(R.pin(RR/'e4-independent-set-20261219a-r2/source/e4_assets.py','4cef65d4c5d34270ddc2af7c3b1251e5fff5ec7bd0b4f004d265f78fb9f035ff'),'nullslot_ea')
    BA=R.mod(R.pin(RR/'astra-fusion-round3-b1-20261219a-source/b1.py','d637feab87546d53d85e8675ef9c1684f1afbe21e1695292d8cc03eada335c4f'),'nullslot_ba')
    spec,ro=EA.canonical();N(set(ro)==set(stems),'H600 axis');group,novel=EA.subgroup_inputs(spec,stems);gt=BA.truth_from_spec(EA,spec,stems,E);w,n=BA.get_weights(E,np,group,stems,novel,gt)
    N(sum(map(len,gt.values()))==4028 and len(novel)==145,'GT cohort')
    wd=BASE/'omdet-native-20261222a';od=wd/'source/score';oseal=R.rd(R.pin(od/'before-labels.json','3fba48a88588911b6b673782dae5a6b5647893f67c41f01c5811e946b2c40cb4'))
    native=R.gz(R.pin(wd/'h600-stock/native.json.gz',oseal['origin']));N(set(native)==set(stems),'real arm stems')
    P1=RR/'dot62-h2x-depth-ordinal-p1-20261221a/score';saved=R.rd(R.pin(P1/'complete.json','57c5ef13772c3e115b3068a7ee2d846e0d726420ac3189644997cf42f0180f02'))
    for p in R.P:
        f=p+'-E10.npz'
        with np.load(R.pin(P1/f,saved['pinned_asset_arrays'][f]),allow_pickle=False) as g:
            N(g['stems'].tolist()==stems,'cached A identity');old={k:g[k] for k in ('ap','winners','per_class')}
        cur=BA.assess(E,np,gt,nullpred[p],stems,w,n,beat,official=True)
        seen=O.E.unpack(basepred[p]);verify=E.score_competition(gt,seen)
        N(abs(verify['mAP50-95']*100-old['ap'][0,0])<1e-8,'official A mismatch')
        wa=old['winners'];wn=cur['winners'];ids=[(s,i) for s in stems for i in range(len(gt[s]))]
        # A different row index can still be the same winning class+geometry.
        swap=[]
        for j in range(10):
            ok=np.flatnonzero((wa[:,j]>=0)&(wn[:,j]>=0));changed=0
            for k in ok:
                s,_=ids[k];changed+=basepred[p][s][int(wa[k,j])][:5]!=nullpred[p][s][int(wn[k,j])][:5]
            swap.append(changed)
        fp=p+'-omdet-noGT.json.gz';real=R.gz(R.pin(od/fp,oseal['assets'][fp]))
        zcohort={}
        for j,c in enumerate(E.CLASSES):
            pick=[s for s in stems if not any(t[0]==j for t in native[s])]
            # All selected full outputs already passed official top100; filter by class afterward.
            cg={s:[b for b in gt[s] if b.category==j] for s in pick}
            result={}
            for tag,bank in [('A',basepred[p]),('null',nullpred[p]),('OmDet',real)]:
                bb={s:[E.Box(int(t[0]),tuple(t[1:5]),t[5]) for t in bank[s] if t[0]==j] for s in pick}
                result[tag]=100*E.score_competition(cg,bb)['per_class'][c]['AP50-95']
            zcohort[c]={'images':len(pick),'gt':sum(map(len,cg.values())),'ap_pct':result}
        stat[p]={'baseline_mAP_pct':float(old['ap'][0,0]),'null_mAP_pct':float(cur['ap'][0,0]),'delta_pp':float(cur['ap'][0,0]-old['ap'][0,0]),'novel145_delta_pp':float(cur['ap'][606,0]-old['ap'][606,0]),'per_class_delta_pp':dict(zip(E.CLASSES,(cur['per_class']-old['per_class']).mean(1).tolist())),'ten_iou_delta_pp':(cur['ap'][0,1:11]-old['ap'][0,1:11]).tolist(),'TP_gain':((wn>=0)&(wa<0)).sum(0).tolist(),'TP_loss':((wa>=0)&(wn<0)).sum(0).tolist(),'different_winner_geometry_when_both_TP':swap,'zero_OmDet_class_image_subset':zcohort}
        arr=OUT/'private'/f'{p}-null-scores.npz'
        if not arr.exists():
            with arr.open('xb') as g:np.savez_compressed(g,stems=stems,**{k:cur[k] for k in ('ap','winners','per_class')})
    N('torch' not in sys.modules,'model loaded by scoring');commit(OUT/'result.json',{'authority':'c3282ce8 section 2.1','classes':list(E.CLASSES),'iou':list(E.IOU_THRESHOLDS),'stages':stages,'pools':stat,'blind_seal':R.sha(a),'compute':beat(),'gpu':False})
if __name__=='__main__':main()
