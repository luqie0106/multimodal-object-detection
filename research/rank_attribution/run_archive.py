"""Original frozen H600 S0 A-raw score split or W-only final-only census, no fit/replay."""
import argparse,fcntl,gzip,hashlib,importlib.util,json,os,pickle,resource,sys,time
from collections import Counter
from pathlib import Path,PurePosixPath

from rank_arms import construct,key,require,support

AUTH='Sentinel_dba51491bce8819195aa2a487dfdc312'
PRIORITY='Sentinel_f05f5cc9155c8191aab21eb43a5ecde7'
PROTOCOL='427da405776f422c1013e39a2acde05d00775566'
CAP={'araw':(480,720),'wonly':(1500,2100)}
NAME={'araw':'mmd-araw-cross-local-20261219a','wonly':'mmd-wonly-final-lineage-20261219a'}
RAM=4<<30; DISK=256<<20
ROOT=Path.home()/'projects/mmd'; RUN=ROOT/'runs/research'
OLD=RUN/'mature-replay-20261217a'; HX=OLD/'rank-hx'; P13=RUN/'compression-20261217a/adaptation/p13'; AS=RUN/'ap-preservation-a-20261216a'
HIST=RUN/'irx-r12-20261213a/train/fixed_pool'; LOCK=ROOT/'runs/ops/cpu-sidecar-guard-20261217a/replay-heavy.lock'; Q=ROOT/'runs/ops/training-queue/state.json'
META=ROOT/'mmd_r38_r39_v16.json'; HOST=ROOT/'runs/ops/recovery-memory-v1-20261218a/admission.py'; ANN=ROOT/'runs/data/mmd-r11-coco/train.json'; GROUP=ROOT/'runs/val/mmd-r4a-scene-reviewed.json'
PINS={META:'9a80707eaff8d22007a1c7c0338c7a54c408504f4eabde336ce18b680d0bf986',
      HOST:'8eb2ff11951dd32dc4b09abfd09b5bae6a08848889b02f65f8711ec4a9d34042',
      ROOT/'e05_competition_eval.py':'22e1ed8895aa9081875fd4385369caa3cf64fad89a6a3bbbd102f1f57ce728a2',
      ROOT/'r38_r39_evaluate.py':'61e0d885e80a6ce34c42b11be99423a449147b0a2c64ecc4449d32614eaf3f40',
      ROOT/'r9_cpu/util.py':'5bfadeed3aa9f94b0005b3cc026cba26840b723330c09bcccc5c044e73a92208',
      AS/'assess.py':'8489724d31cfff6d7f11cfc85e6493d5e01022a5043123bc7076363b7b1cf94d',
      AS/'decode.py':'feb6d4d3e99fc09edd5342af2744eac5fd8a711c390e93fdf5e0fa16869b1d3c',
      RUN/'r22-kiro-20261215/r22.py':'504c311eebdf382b5457b1387f3d33f57c569bb4062c7eee6789a03e2cd996db',
      RUN/'r20-lgf-20261215a/src/w3_coverage_ablation.py':'bbb0b50b4842cce636a9b9b70ba6e52dad4c06a449770b2aa61b7feeab76bdd2'}
AG={ANN:'c5447da8e96a149a91bf7fd6007258b99fa7ba01e26193ce26f785dd50b1c694',
  GROUP:'2f81b0167c74afae5fb2ae193dafdd32b49ffa26d9dcd754158fdb5207e9deb2'}
RP={
'P2E2':{
'pred':'144c048edc8a3fc6a792388f67d4cee9efaa34fa4108efcb5139acd34e402388','ref_ap':'d62dbb4dc0c025e9bf4db583a54d9ca4a842a37a71bdffe32fc29048b4e2aa7f',
'rank.pkl':'794ffe0367d54991f80103226a2554e81e0cd7de7ef83097e2835a0e861f4aa9','rank.json':'ffe3680796468f8a33ed46d4152c12e9408cc52a71488cd91b67c1b0551a8193','A-raw.npz':'08790f0e1c7209f867ae1817931ee04accad68f77e0034c85f6e869f84da2d29',
'HX.pkl':'19f2eb3cd26bca125cfb0aa58bc180ebe29e573cc0b9d42f43f5ce19a127cb7b','HX.json':'37f2e3f8585f921dd6df6a53f16774f7fbebdac3efea41ebad43b60a779fce26','W-only.npz':'1e0963aa28e9aad53680b8e7781fc9d913240afce2baf7003dae6b246cc10684'},
'P13E2':{
'pred':'21a645b25f94d324d23c1e4cb213c709d511d945eae00b23e01967a927876db2','ref_ap':'70cd3d4ccf3dc1d48a18a81320aad6af0fa551d9a4d73c91f8e747aec89cdcf8',
'rank.pkl':'ce0833d2b8249b80f2856aa3b51ef17892df3dbb57550f627db80e19be7947ec','rank.json':'afb5a22a8420078d0331dc782ce278ab785d006fb1e8faddc1b0f21674bfd0d1','A-raw.npz':'93809e9f007013e8f5ba047aea8fdccc10c293b126a9d3ab5dac13b40dcde93f',
'HX.pkl':'4e180b966a6bc49c25fb36ba8ba9de968e36b9f286add2ed9a75da29f508a3e3','HX.json':'1301a1d77923a9d43b803ee5c64024623d2d321204e1d8f72a59fd8e2c313030','W-only.npz':'42b7ab8920605e5e0b882084a4aff343523bd473ae1e7b144df99aee36a864f2'}}
P13REF='5ead126f296453c8346d9a6124add0a5259edd721a179511d071e0d637f628ca'
BASEAP={'P2E2':60.3764695286062,'P13E2':60.46407914011248}
COMMON={'P2E2':(59950,59936,54921,5029,5015),'P13E2':(59969,59962,54955,5014,5007)}


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()
def ck(p,h):
    require(p.is_file() and not p.is_symlink() and sha(p)==h,'pinned identity mismatch: '+str(p))
    return p
def rd(p):
    if p.suffix=='.gz':
        with gzip.open(p,'rt') as f:return json.load(f)
    return json.loads(p.read_bytes())
def pub(path,obj):
    t=path.with_name('.'+path.name+'.pending')
    with t.open('x') as f:
        json.dump(obj,f,allow_nan=False,indent=2,default=lambda x:x.tolist());f.write('\n');f.flush();os.fsync(f.fileno())
    os.link(t,path);t.unlink();fd=os.open(path.parent,os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)

def domain():
    spec=rd(ck(META,PINS[META]));m=spec['manifest'];p=ck(ROOT/m['path'],m['sha256'])
    stems=[PurePosixPath(z.strip().replace('\\','/')).stem for z in p.read_text(encoding='utf-8-sig').splitlines() if z.strip()]
    require(len(stems)==len(set(stems))==600,'frozen H600 manifest')
    return spec,stems

def gpu_priority():
    q=rd(Q);require(not q.get('release_fence') and not any(t['status']=='running' and t['spec'].get('gpu') for t in q['tasks']),
      'yield to native GPU/FIFO, do not compete with L-R/B or guarded transition')

def reopen_box_pickle(f,Box):
    # Pinned native WBF boxes really preserve binary64 NumPy scalar geometry.
    # Do not use unrestricted pickle.load or permit arbitrary constructors.
    import numpy as np
    from numpy.core.multiarray import scalar as numpy_scalar
    class LoadBoxes(pickle.Unpickler):
        def find_class(self,module,name):
            if (module,name)==('e05_competition_eval','Box'):return Box
            if (module,name)==('numpy','dtype'):return np.dtype
            if module in ('numpy.core.multiarray','numpy._core.multiarray') and name=='scalar':return numpy_scalar
            raise pickle.UnpicklingError('unapproved archived class: '+module+'.'+name)
    return LoadBoxes(f).load()


def exact_frames(pool,mode,stems):
    from e05_competition_eval import Box,valid_box
    p=RP[pool];group,arm=('rank','A-raw') if mode=='araw' else ('HX','W-only')
    refdoc=rd(ck(HIST/pool/'predictions.json.gz',p['pred']))
    official=rd(ck(HX/f'{pool}-{group}.json',p[group+'.json']))
    require(official['seal']==p[group+'.pkl'] and arm in official['arms'],'stored result does not seal predictions')
    with ck(HX/f'{pool}-{group}.pkl',p[group+'.pkl']).open('rb') as f:other=reopen_box_pickle(f,Box)[arm]
    require(set(refdoc)==set(stems) and list(other)==stems,'saved candidate frame order/scope not frozen')
    ref={s:[Box(int(b[0]),tuple(b[1:5]),float(b[5])) for b in refdoc[s]] for s in stems}
    for t in (ref,other):require(all(len(a)<=100 and all(valid_box(b) for b in a) for a in t.values()),'invalid archived seats')
    return ref,other,official['arms'][arm],arm

def packets(pool,arm,stems,official,np):
    p=RP[pool]; path=OLD/'P2E2-REF.npz' if pool=='P2E2' else P13/'ledger-ap.npz'
    def take(z,t):
        with np.load(z,allow_pickle=False) as w:
            require(list(w['stems'])==stems,'score archive frame order changed');return {k:w[k] for k in t}
    if pool=='P2E2':r=take(ck(path,p['ref_ap']),('ap','winners','per_class'))
    else:
        z=take(ck(path,p['ref_ap']),('ref_ap','ref'))
        r=dict(ap=z['ref_ap'],winners=z['ref'],per_class=np.asarray(rd(ck(P13/'result-ap.json',P13REF))['ref_class']))
    a=take(ck(HX/f'{pool}-{arm}.npz',p[arm+'.npz']),('ap','winners','per_class'))
    require(abs(float(r['ap'][0,0])-BASEAP[pool])<1e-8 and np.array_equal(a['ap'][0],official['ap'])
        and np.array_equal(a['ap'][0]-r['ap'][0],official['delta']), 'actual existing AP references differ')
    require(r['winners'].shape==a['winners'].shape==(4028,10),'wrong official winner ledger')
    y=a['winners']>=0;z=r['winners']>=0
    require(all(np.array_equal(got,official[k]) for k,got in [('old',z.sum(0)),('new',(y&~z).sum(0)),('loss',(z&~y).sum(0))]),
            'archived match totals differ')
    return r,a

def write_predictions(path,d):
    tmp=path.with_name('.'+path.name+'.pending')
    with tmp.open('xb') as raw:
        with gzip.GzipFile(fileobj=raw,mode='wb',compresslevel=1,mtime=0) as z:
            for arm,rows in d.items():
                for s,bs in rows.items():z.write((json.dumps([arm,s,[[b.category,*b.xywh,b.confidence] for b in bs]],allow_nan=False,separators=(',',':'))+'\n').encode())
        raw.flush();os.fsync(raw.fileno())
    os.link(tmp,path);tmp.unlink();fd=os.open(path.parent,os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)


def evaluation(spec,stems):
    import numpy as np
    import r38_r39_evaluate as E
    sys.path[:0]=[str(AS),str(ROOT)]
    import assess as S
    require(Path(S.__file__).resolve()==AS/'assess.py' and Path(S.ledger.__file__).resolve()==RUN/'r20-lgf-20261215a/src/w3_coverage_ablation.py', 'legacy official scorer import')
    S.ledger.Counter=Counter
    for k in ('truth','dimensions','folds'):
        x=spec[k];ck(ROOT/x['path'],x['sha256'])
    truth,_=E.truth_inputs(ROOT,spec,stems)
    require(list(truth)==stems and sum(map(len,truth.values()))==4028,'truth join changed')
    fold=rd(ROOT/spec['folds']['path'])['folds']
    info={r['stem']:(str(r['scene']),k) for k,part in enumerate(fold) for r in part}
    group=rd(ck(GROUP,AG[GROUP]))['scene_groups']
    older={group[s] for im in rd(ck(ANN,AG[ANN]))['images'] if (s:=Path(im['file_name']).stem) in group}
    novel=np.array([int(s in group and group[s] not in older) for s in stems]);require(novel.sum()==145,'frozen scene split')
    scenes=sorted({z[0] for z in info.values()});require(len(scenes)==364 and set(info)==set(stems),'frozen true scene folds')
    gidx={s:j for j,s in enumerate(scenes)}
    ids=np.asarray([gidx[info[s][0]] for s in stems]);w=np.random.default_rng(20261207).multinomial(364,np.full(364,1/364),size=600)[:,ids]
    weights=np.vstack([np.ones(600,dtype=int),w,*[np.array([int(info[s][1]==k) for s in stems]) for k in range(5)],novel,1-novel])
    counts=np.array([np.bincount([b.category for b in truth[s]],minlength=12) for s in stems]);keys={(s,j):i for i,(s,j) in enumerate((s,j) for s in stems for j in range(len(truth[s])))}
    return np,S,truth,weights,counts,keys,novel


def published_tail(archive,pred,stems,truth,weights,counts,keys,np,S):
    """Score just the two prescribed 145/455 slices, reusing already matched row IDs."""
    flags=[];klass=[];scores=[];image=[]
    for k,s in enumerate(stems):
        t=np.zeros((10,len(pred[s])),bool)
        for j in range(len(truth[s])):
            w=archive['winners'][keys[s,j]]
            for i,b in enumerate(w):
                if b>=0:t[i,b]=True
        flags.append(t);klass.extend(b.category for b in pred[s]);scores.extend(b.confidence for b in pred[s]);image.extend([k]*len(pred[s]))
    flags=np.hstack(flags);klass=np.asarray(klass);scores=np.asarray(scores);image=np.asarray(image); masks=weights[[0,-2,-1]]
    AP=[]
    for k in range(12):
        ix=np.flatnonzero(klass==k);ix=ix[np.argsort(-scores[ix],kind='stable')];hits=flags[:,ix];n=hits.sum(1)
        AP.append(S.R.paired(masks,masks@counts[:,k],image[ix],np.nonzero(hits)[1],np.r_[0,n.cumsum()]))
    a=np.asarray(AP); require(np.max(np.abs(a[:,0]-archive['per_class']))<1e-8,'old score aggregate verification; no rematch')
    keep=[i for i,k in enumerate(S.CLASSES) if k not in ('ball','tricycle')];values=np.c_[a.mean((0,2)),a.mean(0),a[keep].mean((0,2))]
    require(np.max(np.abs(values[0]-archive['ap'][0]))<1e-8,'old 145/455 slice scorer mismatch')
    return np.vstack((archive['ap'],values[1:]))


def dups(pred,ledger,stems,g,keys,np,S):
    from r9_cpu.util import iou_matrix
    ans=np.zeros(10,int)
    for s in stems:
        a,b=pred[s],g[s]
        if not a or not b:continue
        reach=iou_matrix(np.asarray([r.xyxy for r in a]),np.asarray([r.xyxy for r in b]))
        reach*=np.asarray([x.category for x in a])[:,None]==[x.category for x in b]
        best=reach.max(1);w=ledger['winners'][[keys[s,j] for j in range(len(b))]]
        for k,t in enumerate(S.TS):
            mask=np.ones(len(a),bool);q=w[:,k];mask[q[q>=0]]=False;ans[k]+=(mask&(best>=t)).sum()
    return ans


def verify_same_winner_geometry(ref,pred,stems,truth,keys,old,new,np):
    require(np.array_equal(old>=0,new>=0),'cross-image-only changes altered formal match membership')
    for s in stems:
        r,v=ref[s],pred[s]
        for j in range(len(truth[s])):
            i=keys[s,j]
            for a,b in zip(old[i],new[i],strict=True):
                if a>=0:require(key(r[a])==key(v[b]),'cross-image-only changes altered formal winner row identity')


def pair(new,old,np):
    d=new['ap']-old['ap'];u=new['winners']>=0;v=old['winners']>=0
    return dict(delta_pp=d[0],ci_95_pp=np.quantile(d[1:601],(.025,.975),axis=0),folds_pp=d[601:606,0],
        novel145_pp=d[606,0],shared455_pp=d[607,0],new_matches=(u&~v).sum(0),lost_matches=(v&~u).sum(0),
        per_class_by_IoU_delta_pp=new['per_class']-old['per_class'])


def main(mode,job,tag):
    CPU,WALL=CAP[mode];t0=time.monotonic();out=job/'result';here=Path(__file__).resolve().parent
    require(Path.cwd()==ROOT and os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('INVOCATION_ID')
       and 'MMD_GPU_LOCK_FD' not in os.environ and 'MMD_QUEUE_RUN_TOKEN' not in os.environ,
       'native independent CPU service, no GPU token')
    reg=rd(ck(job/'ready.json',tag)); require(reg['approved']==AUTH and reg['priority']==PRIORITY and reg['protocol']==PROTOCOL and reg['study']==mode and
        reg['caps']==dict(cpu_s=CPU,wall_s=WALL,ram_bytes=RAM,swap_bytes=0,gpu_s=0,disk_bytes=DISK) and reg['unit']==NAME[mode]+'.service' and set(reg['files'])=={'run_archive.py','rank_arms.py','launch.sh'},'scope/limits/hash contract')
    for f,h in reg['files'].items():ck(here/f,h)
    require(reg['core'] in (5,6) and os.sched_getaffinity(0)=={reg['core']} and resource.getrlimit(resource.RLIMIT_CPU)[0]<=CPU,'actual CPU isolation')
    cg=Path('/sys/fs/cgroup')/next(s[3:].lstrip('/') for s in Path('/proc/self/cgroup').read_text().splitlines() if s.startswith('0::'))
    require(cg.name==reg['unit'] and int((cg/'memory.max').read_text())==RAM and int((cg/'memory.swap.max').read_text())==0,'effective native cgroup limits')
    sign=rd(job/'independent-review.json');require(sign['outcome']=='INDEPENDENT_RANK_ARCHIVE_CPU_COLD_PASS' and sign['ready_sha256']==tag and sign['study']==mode,'missing independent release sign')
    for f,h in PINS.items():ck(f,h)
    zz=importlib.util.spec_from_file_location('native_historical_guard',HOST);origin=importlib.util.module_from_spec(zz);zz.loader.exec_module(origin);guard=origin.RuntimeGuard(lambda x:print(json.dumps(x),flush=True))
    def gate():
        gpu_priority();guard.check();s=dict(z.split() for z in (cg/'cpu.stat').read_text().splitlines());d=dict(cpu_s=int(s['usage_usec'])/1e6,wall_s=time.monotonic()-t0,
            peak=int((cg/'memory.peak').read_text()),swap=int((cg/'memory.swap.peak').read_text()),disk=sum(p.stat().st_size for p in job.rglob('*') if p.is_file() and not p.is_symlink()))
        require(d['cpu_s']<CPU-4 and d['wall_s']<WALL-10 and d['peak']<=RAM and not d['swap'] and d['disk']<DISK,'frozen resources elapsed');return d
    with LOCK.open('r+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);gate();out.mkdir(exist_ok=False)
        try:
            spec,stems=domain();bank={};seals={};actions={}
            for p in RP:
                r,a,receipt,arm=exact_frames(p,mode,stems);bank[p]=(r,a,receipt,arm)
                if mode=='araw':
                    data,actions[p]=construct(r,a,stems)
                    # The historical exact ledger demands top_predictions(pred)==pred.
                    # Sort stably by score, with original REF row as the tie witness;
                    # never re-run NMS, eligibility or capacity pruning.
                    data={arm:{s:sorted(bs,key=lambda box:-box.confidence) for s,bs in rows.items()} for arm,rows in data.items()}
                    bank[p]+=data,
                    f=out/(p+'-unlabeled-score-arms.jsonl.gz');write_predictions(f,data);seals[p]=sha(f)
                else:
                    common,counts=support(r,a,stems);bank[p]+=common,;actions[p]=counts
                    require(tuple(counts[k] for k in ('old_total','new_total','shared','old_exclusive','new_exclusive'))==COMMON[p],'historic exact final overlap differs')
                gate()
            pub(out/'before-labels-seal.json',dict(study=mode,protocol=PROTOCOL,prediction_seals=seals,
                source_final_hashes={p:[r['pred'],r['rank.pkl' if mode=='araw' else 'HX.pkl']] for p,r in RP.items()},actions=actions,label_values_read=False,resource=gate()))
            np,S,truth,w,count,keys,novel=evaluation(spec,stems);report={}
            for p,(ref,old,receipt,arm,pending) in bank.items():
                r,a=packets(p,arm,stems,receipt,np)
                for z,v in ((r,ref),(a,old)):z['ap']=published_tail(z,v,stems,truth,w,count,keys,np,S)
                if mode=='araw':
                    seal=rd(out/'before-labels-seal.json')['prediction_seals'][p];ck(out/(p+'-unlabeled-score-arms.jsonl.gz'),seal)
                    arms={'REF':r,'FULL':a}
                    for k,pred in pending.items():
                        gate();z=S.assess_arm(pred,truth,stems,w,count,keys,None,p+'-'+k);arms[k]=z
                        if k in ('CROSS','SHUFFLE'):
                            verify_same_winner_geometry(ref,pred,stems,truth,keys,r['winners'],z['winners'],np)
                    pred_bank={'REF':ref,'FULL':old,**pending}
                    actual=[('CROSS','REF'),('LOCAL','REF'),('FULL','REF'),('CROSS','SHUFFLE'),('FULL','CROSS')]
                    report[p]=dict(actions=actions[p],metrics={k:dict(ap=z['ap'][0],per_class=z['per_class'],novel145=z['ap'][606],shared455=z['ap'][607],duplicate_fp=dups(pred_bank[k],z,stems,truth,keys,np,S)) for k,z in arms.items()},comparisons={f'{x}-{y}':pair(arms[x],arms[y],np) for x,y in actual})
                else:
                    measures={}
                    for subset in ('all','novel145','shared455'):
                        tot=Counter()
                        for i,s in enumerate(stems):
                            if subset=='novel145' and not novel[i] or subset=='shared455' and novel[i]:continue
                            common=pending[s]
                            for j,g in enumerate(truth[s]):
                                ii=keys[s,j]
                                for t,(u,v) in enumerate(zip(r['winners'][ii],a['winners'][ii],strict=True)):
                                    if u<0 and v<0:continue
                                    k0=key(ref[s][u]) if u>=0 else None;k1=key(old[s][v]) if v>=0 else None
                                    c=f'{t}/{g.category}/'
                                    if k0 is None:kind='gained_shared' if k1 in common else 'gained_exclusive'
                                    elif k1 is None:kind='lost_shared' if k0 in common else 'lost_exclusive'
                                    elif k0==k1:kind='both_same_geometry'
                                    else:kind='both_changed_geometry'
                                    tot[c+kind]+=1
                        measures[subset]=tot
                    report[p]=dict(support_only=True,four_cell_identified=False,provenance_not_inferred=True,common_values=actions[p],
                        REF_AP=r['ap'][0],W_only_AP=a['ap'][0],official_delta=pair(a,r,np),archived_exact_winner_flow=measures,
                        duplicate_fp={'REF':dups(ref,r,stems,truth,keys,np,S),'W-only':dups(old,a,stems,truth,keys,np,S)})
                gate();pub(out/(p+'-report.json'),report[p]);gate()
            pub(out/'complete.json',dict(outcome='COMPLETE_ARAW_FIVE_OUTPUTS_THREE_NEW' if mode=='araw' else 'COMPLETE_WONLY_FINAL_SUPPORT_ONLY',
                protocol=PROTOCOL,study=mode,fit=False,gpu=False,test1000=False,production=False,old_outputs_not_rematched=True,
                reports={p:sha(out/(p+'-report.json')) for p in report},resource=gate()))
        except BaseException as e:
            pub(out/'stop.json',dict(study=mode,outcome='ENGINEERING_OR_RESOURCE_STOP',reason=repr(e),not_scientific=True));raise

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('mode',choices=CAP); p.add_argument('job',type=Path); p.add_argument('ready_sha');a=p.parse_args()
    sys.path.insert(0,str(ROOT));main(a.mode,a.job,a.ready_sha)
