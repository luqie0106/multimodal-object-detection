"""Ready for a *separately approved* CUDA-hidden single fixed H600 CPU replay.

No FIFO, no launches, no new dependencies. Guard and run-permit are external.
"""
from collections import Counter,defaultdict
import argparse, fcntl, gzip, hashlib, importlib.util, json, math, os, resource, sys, time
from pathlib import Path

from mechanism import APPEND_WEIGHT,observe,row,sparse,traced,bypass,value_layer,iou_matrix,THR

ROOT=Path.home()/'projects/mmd'
OLD=ROOT/'runs/research/ecdet-x-context-paired-20261219a-r1'
SOURCE=Path(__file__).resolve().parent
CORE=ROOT/'runs/research/mature-replay-20261217a/joint/core.py'
LOCK=ROOT/'runs/ops/cpu-sidecar-guard-20261217a/replay-heavy.lock'
HOST=ROOT/'runs/ops/recovery-memory-v1-20261218a/admission.py'
SCOPE='ONCE_ECDET_CONTEXT_ORDINARY_DUAL_ALL12_WBF_BYPASS_H600_CPU'
C=24*60; WALL=32*60; MEM=4<<30; DISK=128<<20
POOL=('P2E2','P13E2')
ARM=('ORDINARY','CONTEXT')
GATES={
 OLD/'gpu-terminal.json':'29c8d132537a2d56da5f7202fd1c77bed81f4d93185e8892c98698ac8084939c',
 OLD/'export-seal.json':'d44964bf7b1c22475e6bda0b8eea946e5974aba3d726d32a85e49e270b94daff',
 OLD/'score-result.json':'f51df724c3ef0684ccafe06412c3d0d743c30da9ded16697843af83f520f96db',
 OLD/'score-terminal.json':'717f1e959817953e6d2f715df8592a03eaac334c5b0615c384715900e639ae31',
 CORE:'59890746152df9d25786f367b4cd44c51ad08b572ca02e684729448d17a5ebea',
 ROOT/'research/r44_production/fusion.py':'9f5d9b0ba0b1bdf2b6e4c9e129459058d404b34868b79b964ef1eafbbbfa887b',
 ROOT/'postproc_eval.py':'cdb6f6eef11ee59e5a4c010347c018ad7e7bd2529c7c76c9a3803f559675d702',
 ROOT/'e05_competition_eval.py':'22e1ed8895aa9081875fd4385369caa3cf64fad89a6a3bbbd102f1f57ce728a2',
 HOST:'8eb2ff11951dd32dc4b09abfd09b5bae6a08848889b02f65f8711ec4a9d34042',
}
BANK={'ORDINARY':'92173fb09ed4e8c794cd68669a717b54742292c1a2f72045b5b3b922353db992',
      'CONTEXT':'56e275a9267fb279f42cfd704c71b92898189878b8dac799b8fa4c8174b097ad'}


def H(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def ck(p,h):
    if H(p)!=h:raise RuntimeError('asset drift '+str(p))
    return p
def rd(p):return json.loads(p.read_text())
def gz(p):
    with gzip.open(p,'rt') as f:return json.load(f)
def pub(p,obj):
    q=p.with_suffix('.pending')
    with q.open('x') as f:
        json.dump(obj,f,indent=2,allow_nan=False)
        f.write('\n');f.flush();os.fsync(f.fileno())
    os.link(q,p);q.unlink()
def compact(q):return json.dumps(q,separators=(',',':'),allow_nan=False)
def module(path,name):
    s=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m


def assets():
    """Small metadata only; do not parse candidates/GT/run any replay in prep."""
    for p,h in GATES.items():ck(p,h)
    e=rd(OLD/'export-seal.json');t=rd(OLD/'score-terminal.json')
    assert t['outcome']=='COMPLETE' and t['sha']==GATES[OLD/'score-result.json']
    assert e['updates']==e['ema_updates']==[1400,1400] and not e['h600_labels_read'] and e['no_test1000']
    scopes={}
    for a in ARM:
        p=OLD/'arms'/a
        q=rd(ck(p/'export.json',e['arms'][a]))
        assert q['bank_sha256']==BANK[a] and q['images']==600 and not q['open_annotations'] and q['test1000'] is False
        file=p/'h600-native.json.gz';ck(file,q['bank_sha256'])
        scopes[a]=dict(bytes=file.stat().st_size,images=q['images'],candidate_sha256=q['bank_sha256'],
                       train_endpoint_sha256=q['checkpoint_sha256'],raw_rows=q['raw_rows'])
    return dict(scope=SCOPE,arms=scopes,old_full_score_sha256=t['sha'],cpu_new_replay=False,labels_opened=False)


def guarded(p,o):
    p=rd(p)
    cg=Path('/sys/fs/cgroup')/next(s[3:].lstrip('/') for s in Path('/proc/self/cgroup').read_text().splitlines() if s.startswith('0::'))
    assert (p['scope']==SCOPE and p['out']==str(o) and p['sources']=={x:H(SOURCE/x) for x in ('experiment.py','mechanism.py')}
            and p['limits']==dict(cpu_core_s=C,wall_s=WALL,mem_bytes=MEM,disk_bytes=DISK,gpu=0,swap=0))
    from re import fullmatch
    assert p['approval']!='Sentinel_05ca75666a2481918352398d7d188816' and fullmatch(r'Sentinel_[0-9a-f]{32}',p['approval'])
    assert (os.getenv('CUDA_VISIBLE_DEVICES')=='' and 'MMD_GPU_LOCK_FD' not in os.environ
            and os.getenv('INVOCATION_ID') and os.sched_getaffinity(0)=={6}
            and int((cg/'memory.max').read_text())<=MEM and int((cg/'memory.swap.max').read_text())==0)
    t=time.monotonic();queue_checked=[-1e12]
    host=module(HOST,'existing_specialist_sidecar_guard').RuntimeGuard(lambda r:print(compact(r),flush=True))
    def check():
        now=time.monotonic()
        if now-queue_checked[0]>=5:
            q=rd(ROOT/'runs/ops/training-queue/state.json')
            if q.get('release_fence') and q['release_fence'].get('gpu') or any(
                    x['status']=='running' and x['spec'].get('gpu') for x in q['tasks']):
                raise RuntimeError('original higher-priority GPU is active; do not block it')
            queue_checked[0]=now
        host.check()
        z=dict(v.split() for v in (cg/'cpu.stat').read_text().splitlines())
        x=dict(cpu_core_s=int(z['usage_usec'])/1e6,wall_s=time.monotonic()-t,
               peak_bytes=int((cg/'memory.peak').read_text()),
               disk_bytes=sum(f.stat().st_size for f in o.rglob('*') if f.is_file()))
        if (x['cpu_core_s']>=C-12 or x['wall_s']>=WALL-12 or x['disk_bytes']>=DISK-(8<<20)
                or int((cg/'memory.swap.current').read_text())):raise TimeoutError('frozen actual envelope')
        return x
    return check


def rows_per_block(core,n,a,stems,j):
    p=OLD/'scoring'/f'{n}-{a}-all12-{j:03}.json.gz'
    z=gz(p)
    assert z['gpu_seal']==GATES[OLD/'export-seal.json'] and set(z['rows'])==set(stems)
    return core.E.unpack(z['rows'])


def execute(o,guard):
    q=assets();sys.path.insert(0,str(ROOT))
    core=module(CORE,'fixed_mature_specialist')
    raw={}
    for a in ARM:
        k=gz(OLD/'arms'/a/'h600-native.json.gz')
        assert k['checkpoint_sha256']==q['arms'][a]['train_endpoint_sha256']
        raw[a]=core.take(k['raw'],thr=.7,minp=.001)
        del k
    assert len(core.stems)==600 and len(core.streams)==25 and core.labels.count('C3')==1
    pths={}
    for n in POOL:
        core.switch(n);w0=core.ww.tolist();w=w0+[APPEND_WEIGHT]
        assert sum(w0)==(38.5 if n=='P2E2' else 42.5)
        f=o/f'{n}-noGT.jsonl.gz'
        with gzip.open(f,'xt',compresslevel=1) as dest:
            for j in range(0,600,30):
                guard()
                S=core.stems[j:j+30]
                oldbanks={a:rows_per_block(core,n,a,S,j) for a in ARM}
                for stem in S:
                    b=[v[stem] for _,v,_ in core.streams]
                    base=traced(core,b,w0)
                    ref=value_layer(core,base[0],b,stem,sum(w0))[0]
                    if ref!=core.refs[n][stem]:raise RuntimeError('zero-label REF exact replay mismatch')
                    d={};old_groups=set(base[2])
                    for a in ARM:
                        new=raw[a][stem];groups=traced(core,b+[new],w)
                        old_fin,old_stage,old_top200,old_adm=value_layer(core,groups[0],b,stem,sum(w))
                        if old_fin!=oldbanks[a][stem]:raise RuntimeError('sealed augmented WBF exact replay mismatch')
                        bp,ids=bypass(core,base,new,sum(w),len(w))
                        fin,st,base_top200,base_adm=value_layer(core,bp,b,stem,sum(w))
                        d[a]=dict(native=[row(x) for x in new],
                            WBF=sparse(groups[0],groups[2],old_stage,old_top200,old_adm,base[2]),
                            BYPASS=sparse(bp,ids,st,base_top200,base_adm,base[2]),
                            prediction=[row(x) for x in fin],statically_changed_mature_cluster_count=
                               sum(bool(pg) and pg not in old_groups for pg in
                                  (tuple(x for x in g if x[0]!=25) for g in groups[2])))
                    dest.write(compact([stem,d])+'\n')
                if n==POOL[0] and j==0:pub(o/'label-free-prefix30.json',dict(pool=n,images=30,
                           all_two_arms_and_reference_exact=True,resources=guard(),labels_opened=False))
        with f.open('rb') as fr:os.fsync(fr.fileno())
        pths[n]=H(f)
    pub(o/'label-free-seal.json',dict(scope=SCOPE,no_refit=True,H600_rows_per_pool=600,
                                 old_anchor=q['old_full_score_sha256'],predictions=pths,read_labels_prior=False))
    # Labels strictly downstream of immutable predictions and exact match to each old WBF arm.
    from e05_competition_eval import score_competition
    _,truth,_,_,_=core.evaluation()
    pre_ingress={a:gz(OLD/'arms'/a/'h600-native.json.gz')['raw'] for a in ARM}
    rawold=rd(OLD/'score-result.json')['pools']
    report={}
    for n in POOL:
        guard()
        core.switch(n);w=sum(core.ww)+2
        p={a:{} for a in ARM};byarm={a:{v:Counter() for v in ('WBF','BYPASS')} for a in ARM}
        redundancy={a:Counter() for a in ARM}
        with gzip.open(ck(o/f'{n}-noGT.jsonl.gz',pths[n]),'rt') as f:
            for j,line in enumerate(f,1):
                s,d=json.loads(line);assert s==core.stems[j-1]
                g=[row(v) for v in truth[s]]
                oref=[row(v) for v in core.refs[n][s]]
                obase=iou_matrix(core.np,[row(b) for _,v,_ in core.streams for b in v[s] if b.confidence>=.001],g)
                old_raw=obase.max(0) if len(obase) else core.np.zeros(len(g))
                for a,q in d.items():
                    p[a][s]=q['prediction']
                    z=redundancy[a]
                    nIoU=iou_matrix(core.np,q['native'],g)
                    source_native=nIoU.max(0) if len(nIoU) else core.np.zeros(len(g))
                    source_beforeNms=iou_matrix(core.np,[b for b in pre_ingress[a][s] if b[5]>=.001],g)
                    before=source_beforeNms.max(0) if len(source_beforeNms) else core.np.zeros(len(g))
                    for t in THR:
                        z[f'native_correct_before_source_NMS70@{t}']+=int((before>=t).sum())
                        z[f'native_GT_coverage_lost_at_source_NMS70@{t}']+=int(((before>=t)&(source_native<t)).sum())
                        z[f'native_correct_already_in_mature_raw@{t}']+=int(((source_native>=t)&(old_raw>=t)).sum())
                        z[f'native_correct_not_in_mature_raw@{t}']+=int(((source_native>=t)&(old_raw<t)).sum())
                    z['changed_observed_mature_cluster_groups']+=q['statically_changed_mature_cluster_count']
                    for k in byarm[a]:observe(byarm[a][k],core.np,q['native'],q[k],oref,g,w,core.CUTOFF)
                if j%30==0:guard()
        report[n]={}
        for a in ARM:
            v=score_competition(truth,core.E.unpack(p[a]))
            old=rawold[n][a+'-all12']['headline']['ap'][0]
            ref=rawold[n]['REF']['headline']['ap'][0]
            pct=100*v['mAP50-95']
            report[n][a]=dict(wbf_mAP_pct=old,bypass_mAP_pct=pct,bypass_minus_wbf_pp=pct-old,
                 base_ref_mAP_pct=ref,bypass_minus_ref_pp=pct-ref,diagnostics=dict(redundancy[a]),
                 gt_opportunity_not_true_positive_AP={k:{'|'.join(j):v for j,v in x.items()} for k,x in byarm[a].items()})
        f=report[n];f['difference_of_deltas_pp']=f['CONTEXT']['bypass_minus_wbf_pp']-f['ORDINARY']['bypass_minus_wbf_pp']
    pub(o/'report.json',dict(outcome='COMPLETE_H600_FIXED_ALL12_WBF_BYPASS',results=report,resources=guard(),
                 label_free_seal_sha256=H(o/'label-free-seal.json'),no_Test1000=True,gpu=0,fitting=False))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--asset-check-only',action='store_true')
    p.add_argument('--permit',type=Path)
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    if a.asset_check_only:
        assert a.permit is None and a.out is None
        print(compact(assets()));return
    assert a.out and a.permit and a.out.is_absolute() and not a.out.exists()
    assert a.out.parent.is_relative_to(ROOT/'runs'/'research')
    with LOCK.open('r+b') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        guard=guarded(a.permit,a.out)
        a.out.mkdir(mode=0o700)
        try:
            execute(a.out,guard)
        except BaseException as e:
            pub(a.out/'terminal.json',dict(outcome='EXECUTION_OR_RESOURCE_STOP',error=repr(e),
                 has_sealed_label_free_bank=(a.out/'label-free-seal.json').exists(),no_scientific_negative=True))
            raise
        pub(a.out/'terminal.json',dict(outcome='COMPLETE',report_sha256=H(a.out/'report.json'),resources=guard()))

if __name__=='__main__':main()
