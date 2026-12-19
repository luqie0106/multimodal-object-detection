"""One frozen, isolated E4 study. No WBF, labels-before-seal, GPU or FIFO writes."""
from collections import Counter
import argparse, contextlib, fcntl, gzip, hashlib, json, os, resource, sys, time
from pathlib import Path

import e4_assets as A

AUTH='Sentinel_97e7ac7038fc81919e1b813712b63a56'
SCOPE='E4_ORDINARY_ONLY_SAME_SEAT_INDEPENDENT_SET'
DOC='fc44c011b562556168cecb81a8c274f406697782'
C=1080;W=1440;M=4<<30;D=256<<20
DATE='20261219a-r1'
BASE=A.RUN/f'e4-independent-set-{DATE}';SRC=BASE/'source'
LOCK=A.ROOT/'runs/ops/cpu-sidecar-guard-20261217a/replay-heavy.lock'
LIVE=A.ROOT/'runs/ops/training-queue/state.json'
AP=A.RUN/'ap-preservation-a-20261216a'
HIST=A.RUN/'irx-r12-20261213a/train/fixed_pool'
ORD=A.RUN/'ecdet-x-context-paired-20261219a-r1/score-result.json'
REF={'P2E2':'144c048edc8a3fc6a792388f67d4cee9efaa34fa4108efcb5139acd34e402388',
     'P13E2':'21a645b25f94d324d23c1e4cb213c709d511d945eae00b23e01967a927876db2'}
REFAP={'P2E2':60.3764695286062,'P13E2':60.46407914011248}
FILES=('e4_assets.py','mechanism.py','run_e4.py','launch.sh','test_mechanism.py')
PINS={
 A.ROOT/'e05_competition_eval.py':A.E05_SHA,A.ROOT/'postproc_eval.py':A.SUBMIT_SHA,
 A.ROOT/'r9_cpu/util.py':'5bfadeed3aa9f94b0005b3cc026cba26840b723330c09bcccc5c044e73a92208',
 A.ROOT/'r9_cpu/d2_rt_duplicates_lib.py':A.NMS_SHA,
 A.ROOT/'r38_r39_evaluate.py':'61e0d885e80a6ce34c42b11be99423a449147b0a2c64ecc4449d32614eaf3f40',
 A.HOST:A.HOST_SHA,
 AP/'assess.py':'8489724d31cfff6d7f11cfc85e6493d5e01022a5043123bc7076363b7b1cf94d',
 AP/'decode.py':'feb6d4d3e99fc09edd5342af2744eac5fd8a711c390e93fdf5e0fa16869b1d3c',
 A.RUN/'r22-kiro-20261215/r22.py':'504c311eebdf382b5457b1387f3d33f57c569bb4062c7eee6789a03e2cd996db',
 A.RUN/'r20-lgf-20261215a/src/w3_coverage_ablation.py':'bbb0b50b4842cce636a9b9b70ba6e52dad4c06a449770b2aa61b7feeab76bdd2',
 ORD:'f51df724c3ef0684ccafe06412c3d0d743c30da9ded16697843af83f520f96db',
 HIST/'summary.json':'1d62d9ca1f826c8aad2316a54a42458f98ed7dfa4a478afb2d1957692b892e85',
 A.BYP/'report.json':'28eda488f36a669f7ae3c92096bae9190c9cff534bc2796efbb81c9c15227e7a',
}
ARMS=('REF','Append','Singleton','Set')

def require(ok,msg):
    if not ok:raise RuntimeError(msg)
def pub(p,z,**kw):
    t=p.with_name('.'+p.name+'.pending')
    with t.open('x') as f:
        json.dump(z,f,allow_nan=False,indent=2,**kw)
        f.write('\n');f.flush();os.fsync(f.fileno())
    os.link(t,p);t.unlink()
    fd=os.open(p.parent,os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)
def safe_host():
    q=A.read(LIVE)
    require(not q.get('release_fence') and not any(t['status']=='running' and t['spec'].get('gpu') for t in q['tasks']),
            'do not compete with a GPU job or undocumented resource fence')
def manifest(tag):
    p=A.read(A.verify(BASE/'ready.json',tag))
    require(p['scope']==SCOPE and p['approval']==AUTH and p['protocol']==DOC
         and p['limits']==dict(cpu_s=C,wall_s=W,bytes=M,disk=D,swap=0,gpu=0)
         and set(p['files'])==set(FILES),'independent scope/limits differ')
    for n,h in p['files'].items():A.verify(SRC/n,h)
    return p

def prepare(args):
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and Path(__file__).resolve().parent==SRC,'exact staged cold CPU path')
    require(not (BASE/'ready.json').exists() and not (BASE/'result').exists(),'no overwrite or resume')
    fs=json.loads(args.sources)
    require(set(fs)==set(FILES) and len(args.revision)==40,'independently reviewed full source pin needed')
    for n,h in fs.items():A.verify(SRC/n,h)
    for p,h in PINS.items():A.verify(p,h)
    spec,stems=A.canonical()
    # Cold: stat old predictions/labels; never parse their contents, never preload candidate/GT.
    need=[A.RF,A.LT,A.BYP/'label-free-seal.json',A.ANN,A.G]
    need += [A.BYP/f'{k}-noGT.jsonl.gz' for k in REF]+[HIST/k/'predictions.json.gz' for k in REF]
    need += [A.ROOT/spec[k]['path'] for k in ('truth','dimensions','folds')]
    a={str(f.relative_to(A.ROOT)):f.stat().st_size for f in need}
    pub(BASE/'ready.json',dict(scope=SCOPE,approval=AUTH,protocol=DOC,release_source=args.revision,
        images=len(stems),sources_seen=a,files=fs,limits=dict(cpu_s=C,wall_s=W,bytes=M,disk=D,swap=0,gpu=0),
        label_values_opened=False,read_large_payload=False,gpu=False,run=False))
    print(A.sha(BASE/'ready.json'))

class Meter:
    def __init__(self,out,core):
        require(core in (5,6,13) and os.sched_getaffinity(0)=={core}
            and os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('INVOCATION_ID')
            and resource.getrlimit(resource.RLIMIT_CPU)[0]<=C and Path.cwd()==A.ROOT,
            'requires actual native one-physical-core systemd, approved CPU ceiling, CUDA hidden')
        cg=next(z.split('::',1)[1] for z in Path('/proc/self/cgroup').read_text().splitlines() if z.startswith('0::'))
        self.cg=Path('/sys/fs/cgroup')/cg.lstrip('/')
        require(int((self.cg/'memory.max').read_text())==M and int((self.cg/'memory.swap.max').read_text())==0,'wrong real cgroup')
        self.out=out;self.start=time.monotonic()
    def __call__(self):
        safe_host()
        s=dict(r.split() for r in (self.cg/'cpu.stat').read_text().splitlines())
        z=dict(cpu_s=int(s['usage_usec'])/1e6,wall_s=time.monotonic()-self.start,
            ram_peak=int((self.cg/'memory.peak').read_text()),swap=int((self.cg/'memory.swap.peak').read_text()),
            disk_bytes=sum(p.stat().st_size for p in self.out.glob('*') if p.is_file()))
        require(z['cpu_s']+3<C and z['wall_s']+5<W and z['ram_peak']<=M and not z['swap'] and z['disk_bytes']<=D,
                'hard budget window exceeded')
        return z

def discover(stems,met,out):
    import numpy as np
    from e05_competition_eval import Box
    from mechanism import decode,box,row
    # Historical witness ingress did not rerun a candidate geometry gate.
    # Reproduce its exact Box cast before the same native NMS on RF only.
    witness_box=lambda v:Box(int(v[0]),tuple(v[1:5]),float(v[5]))
    by=A.ec_inputs();pairs=A.actual_witnesses(stems,witness_box,np)
    ref={k:A.read(A.verify(HIST/k/'predictions.json.gz',v)) for k,v in REF.items()}
    require(all(set(p)==set(stems) for p in ref.values()),'REF missing/mismatched H600')
    counts={p:Counter() for p in REF}
    last=met()
    # One simultaneous first 30 (both pools), used as-is in final evaluation.
    with contextlib.ExitStack() as st:
        ing={p:st.enter_context(gzip.open(f,'rt')) for p,f in by.items()}
        sink={p:st.enter_context(gzip.open(out/(p+'-NO_GT.jsonl.gz'),'xt',compresslevel=1)) for p in REF}
        for j,s in enumerate(stems):
            native0=None
            for p in REF:
                stem,lanes=json.loads(next(ing[p]))
                require(stem==s and 'ORDINARY' in lanes,'ORD sealed row order differs')
                native=lanes['ORDINARY']['native']
                if native0 is None:native0=native
                else:require(native==native0,'different native ORD input across exact mature pools')
                v,c,ids=decode([box(r) for r in ref[p][s]],[box(r) for r in native],[z[s] for z in pairs])
                # Already-sealed lineage: physical source row outside ORD-augmented
                # exact pre200, not inferred from geometry. The existing trace
                # distinguishes passed pre200 but dedup, from physically outside.
                observed=lanes['ORDINARY']['WBF']
                q0={j for z in observed for j in z[0]}
                q1={j for z in observed if z[5] in ('scored','dedup_exact_xywh') for j in z[0]}
                for role,z in ids.items():
                    c[role+'_outside_exact_old_ORD_WBF_pre200']=sum(i in q0 and i not in q1 for i in z.values())
                    c[role+'_origin_not_in_old_ORD_WBF_trace']=sum(i not in q0 for i in z.values())
                counts[p].update(c)
                sink[p].write(json.dumps([s,{k:[row(b) for b in v[k]] for k in v},ids],
                                          allow_nan=False,separators=(',',':'))+'\n')
            if (j+1)%15==0:
                z=met()
                if j==29:
                    decode_cpu=z['cpu_s']-last['cpu_s'];decode_wall=z['wall_s']-last['wall_s']
                    est=dict(prefix_images_in_each_pool=30,observed=z,actions={p:dict(c) for p,c in counts.items()},
                         cpu_upper=z['cpu_s']+decode_cpu*19*1.2+480,
                         wall_upper=z['wall_s']+decode_wall*19*1.2+540,
                         labels_opened=False,
                         fixed_note='480 CPU/540 wall reserved for same E05 and bootstrap/ledger on eight datasets')
                    pub(out/'prefix30.json',est)
                    require(est['cpu_upper']<C and est['wall_upper']<W,'first30 full-study budget projection fails')
        require(all(not f.readline() for f in ing.values()),'extra sealed ORD rows')
    for p in REF:
        with (out/(p+'-NO_GT.jsonl.gz')).open('rb') as f:os.fsync(f.fileno())
    hist={p:A.sha(out/(p+'-NO_GT.jsonl.gz')) for p in REF}
    pub(out/'predictions-seal.json',dict(protocol=DOC,scope=SCOPE,stems=len(stems),old_REF=REF,hashes=hist,
        action={p:dict(c) for p,c in counts.items()},no_fold_or_labels_used=True,gpu=False))
    return hist,ref,counts

def actual_score_import():
    # Old assess/decode has its own module named assets; never shadow it.
    sys.path[:0]=[str(AP),str(A.ROOT)]
    import assess
    legacy=sys.modules.get('assets')
    historical=A.RUN/'r20-lgf-20261215a/src/assets.py'
    require(Path(assess.__file__).resolve()==AP/'assess.py' and legacy and
        Path(legacy.__file__).resolve()==historical,'wrong legacy evaluator dependency closure')
    return assess

def cold_import(tag):
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and Path.cwd()==A.ROOT and
         not (BASE/'result').is_dir(),'cold import route only')
    q=manifest(tag)
    # Cold test explicitly fails if assessment modules try to open candidate,
    # annotations, image pixels or evaluator assets; safe read of source only.
    def deny(event,args):
        if event!='open' or not args or not isinstance(args[0],(str,bytes,os.PathLike)):return
        p=os.fsdecode(args[0])
        if p.endswith(('.gz','.npz','.npy','.pkl','.joblib','.pth','.jpg','.png')) or '/datasets/' in p or p.endswith('/train.json'):
            raise RuntimeError('cold no-data import attempted to open payload '+p)
    sys.addaudithook(deny)
    fixed=actual_score_import()
    from mechanism import PrefixMatching
    print(json.dumps(dict(outcome='ACTUAL_TX_COLD_E05_SCORER_IMPORT_WITH_DATA_OPENS_DENIED',
          source=q['release_source'],ready_sha256=tag,assessor=str(fixed.__file__),
          formal_python=sys.executable,gpu=False,scored=False,no_candidates_read=True,no_labels_read=True)))

def score(spec,stems,out,seals,refs,counts,met):
    import numpy as np
    from e05_competition_eval import Box,CLASSES,IOU_THRESHOLDS
    from mechanism import box,xy
    from r9_cpu.util import iou_matrix
    import r38_r39_evaluate as E
    require(A.read(out/'predictions-seal.json')['hashes']==seals,'predictions must seal before truth')
    for p,h in seals.items():A.verify(out/(p+'-NO_GT.jsonl.gz'),h)
    fixed=actual_score_import()
    g,dims=E.truth_inputs(A.ROOT,spec,stems)
    require(list(g)==stems and sum(map(len,g.values()))==4028,'new/mismatched truth')
    group,novel=A.subgroup_inputs(spec,stems)
    scenes=sorted({g0 for g0,f in group.values()})
    stamps={g:i for i,g in enumerate(scenes)}
    ids=np.asarray([stamps[group[s][0]] for s in stems])
    rng=np.random.default_rng(20261207)
    draw=rng.multinomial(364,np.full(364,1/364),size=600)[:,ids]
    novel_mask=np.asarray([s in novel for s in stems],dtype=int)
    masks=np.asarray([[int(group[s][1]==k) for s in stems] for k in range(5)],dtype=int)
    w=np.vstack([np.ones(600,dtype=int),draw,masks,novel_mask,1-novel_mask])
    count=np.asarray([np.bincount([b.category for b in g[s]],minlength=12) for s in stems])
    keys={(s,j):i for i,(s,j) in enumerate((s,i) for s in stems for i in range(len(g[s])))}
    def duplicate(pred,a):
        ans=np.zeros(10,int)
        for s in stems:
            pp=pred[s];gg=g[s];bb=len(pp)
            if not bb or not gg:continue
            z=iou_matrix(xy(pp),xy(gg))*(np.asarray([b.category for b in pp])[:,None]==[b.category for b in gg])
            possible=z.max(1)
            y=a['winners'][[keys[s,k] for k in range(len(gg))]]
            for t,c in enumerate(IOU_THRESHOLDS):
                flags=np.ones(bb,bool)
                p=y[:,t];flags[p[p>=0]]=False
                ans[t]+=(flags&(possible>=c)).sum()
        return ans
    def value(a,n):
        return dict(map_pct=float(a['ap'][0,0]),AP_by_IoU_pct=a['ap'][0,1:11],
            per_class_by_IoU_pct=dict(zip(CLASSES,a['per_class'])),folds_pct=a['ap'][601:606,0],
            novel145_pct=float(a['ap'][606,0]),shared455_pct=float(a['ap'][607,0]),TP=a['tp'],FP=a['fp'],
            duplicate_FP_with_any_same_class_GT_IoU_by_threshold=n)
    def pair(a,b):
        d=a['ap']-b['ap'];c=a['winners']>=0;r=b['winners']>=0
        return dict(mAP_pp=float(d[0,0]),delta_by_IoU_pp=d[0,1:11],ci95_mAP_pp=np.quantile(d[1:601,0],[.025,.975]),
          fold_deltas_pp=d[601:606,0],novel145_pp=float(d[606,0]),shared455_pp=float(d[607,0]),
          newly_matched=(c&~r).sum(0),lost=(r&~c).sum(0))
    historical=A.read(A.verify(A.BYP/'report.json',PINS[A.BYP/'report.json']))
    old=A.read(A.verify(ORD,PINS[ORD]))['pools']
    report={}
    for p in REF:
        bank={'REF':{s:[box(x) for x in refs[p][s]] for s in stems}}
        with gzip.open(A.verify(out/(p+'-NO_GT.jsonl.gz'),seals[p]),'rt') as f:
            for k,v in enumerate(f):
                s,d,ids=json.loads(v)
                require(s==stems[k],'sealed output order differs')
                for n,r in d.items():bank.setdefault(n,{})[s]=[box(x) for x in r]
        tot={}
        for arm in ARMS:
            met()
            a=fixed.assess_arm(bank[arm],g,stems,w,count,keys,None,p+'-'+arm)
            tot[arm]=a
        require(abs(float(tot['REF']['ap'][0,0])-REFAP[p])<1e-8,'historical exact E05 baseline AP differs')
        report[p]=dict(arms={k:value(v,duplicate(bank[k],v)) for k,v in tot.items()},
            comparisons={f'{arm}-{baseline}':pair(tot[arm],tot[baseline]) for arm,baseline in
              (('Append','REF'),('Singleton','REF'),('Set','REF'),('Set','Append'),('Set','Singleton'))},
            historical_ORD_WBF_mAP_pct=old[p]['ORDINARY-all12']['headline']['ap'][0],
            historical_ORD_BYPASS_mAP_pct=historical['results'][p]['ORDINARY']['bypass_mAP_pct'],
            action=dict(counts[p]))
        np.savez_compressed(out/(p+'-paired.npz'),stems=stems,**{
            k+'_'+name:a[name] for k,a in tot.items() for name in ('ap','winners','per_class','lengths')})
        pub(out/(p+'-report.json'),report[p],default=lambda a:a.tolist())
    return report

def main():
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest='mode',required=True)
    c=sub.add_parser('prepare');c.add_argument('revision');c.add_argument('sources')
    c=sub.add_parser('cold-import');c.add_argument('ready')
    c=sub.add_parser('run');c.add_argument('ready');c.add_argument('--core',type=int,required=True)
    a=p.parse_args()
    if a.mode=='prepare':return prepare(a)
    if a.mode=='cold-import':return cold_import(a.ready)
    q=manifest(a.ready);safe_host()
    v=A.read(BASE/'independent-review.json')
    require(v['outcome']=='INDEPENDENT_PASS_E4_BODY_AND_SEAL' and v['source']==q['release_source']
         and v['ready_sha256']==a.ready,'no independent exact reviewed frozen source')
    out=BASE/'result';met=Meter(out,a.core);os.umask(0o077)
    with LOCK.open('r+b') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        safe_host()
        out.mkdir()
        try:
            for k,h in PINS.items():A.verify(k,h)
            spec,stems=A.canonical()
            sys.path[:0]=[str(A.ROOT)]
            seals,refs,counts=discover(stems,met,out)
            if not sum(v['new_slots'] for v in counts.values()):
                pub(out/'complete.json',dict(outcome='E4_NO_EFFECTIVE_ELIGIBLE_SEAT_NOT_SCIENTIFIC_STOP',protocol=DOC,
                    scope=SCOPE,ready_sha256=a.ready,gpu=0,labels_read=False,predictions_sealed=True,resource=met()))
                return 0
            d=score(spec,stems,out,seals,refs,counts,met)
            pub(out/'complete.json',dict(outcome='COMPLETE_E4_FROZEN_H600',protocol=DOC,scope=SCOPE,
               ready_sha256=a.ready,gpu=0,Test1000=False,training=False,production=False,
               resource=met(),prediction_seal_sha256=A.sha(out/'predictions-seal.json'),pools=d),default=lambda a:a.tolist())
        except Exception as exc:
            pub(out/'complete.json',dict(outcome='E4_STOP_ENGINEERING_OR_RESOURCE_NOT_SCIENTIFIC',
                error=repr(exc),protocol=DOC,scope=SCOPE,gpu=0,Test1000=False,training=False,
                prefix_retained=(out/'prefix30.json').is_file(),prediction_sealed=(out/'predictions-seal.json').is_file()))
            return 1
    return 0
if __name__=='__main__':raise SystemExit(main())
