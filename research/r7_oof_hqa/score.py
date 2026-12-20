"""Detached exact E05 S0 HQA scorer. No run without separate signed finish gate."""
from dataclasses import replace
from pathlib import Path
import fcntl,gzip,math,os,pickle,re,resource,signal,struct,sys,time
import contract as K

POOL=dict(P2E2=38.5,P13E2=42.5)
CORE=K.ROOT/'runs/research/mature-replay-20261217a/stage2-recovery/core.py'
CORE_SHA='4299242d61acc47a0d83d70710de67942832648a2ad225b1435dc2a9035311d9'
OLD_CONTRACT=K.ROOT/'runs/research/irx-real-k-pair-20261217a/source/contract.py'
OLD_CONTRACT_SHA='e33f3ee381cf05d7b45c383f74fba93fcc9f5de4f8652a9c0b9be291143a6bfc'
REF_ARRAY_ROOT=K.ROOT/'runs/research/astra-codetr-l6-b10-append-dual-20261218a/ledger'
REF_ARRAYS={'P2E2':'d62dbb4dc0c025e9bf4db583a54d9ca4a842a37a71bdffe32fc29048b4e2aa7f',
            'P13E2':'cc622bc532e6182c3cb150665efe0e69f1e809183868b0e60c6e1c603cc08b73'}
OLD=K.ROOT/'runs/research/astra-h2x-e10-score-20261219a'
OLD_METRICS='77c4f27058b5922f0207a4bb007761ad1b1badb492969c7dae6a7864fceb9dfd'
OLD_ARMS='4ce5df6894b5ed2d0929cf096704dc5298ec50448e7b265c3e0f5b7e61046e69'
OLD_RAW='f9de9a8f45e710756ee25e82520d34d27f63a5696b930dea3644697763ef24f6'
OVERLAY_DIR=K.ROOT/'runs/research/astra-fusion-round3-a-20261219a-r1-source'
OVERLAY_SOURCE='3cd89c4903d8913085bd51a3536c1acbd333911ea7490a941a48628e75740367'
OVERLAY_MAN='d4860bbe7093a4466913e947c7474572c2a64b682e3b66a94dfd26575ef237c5'
SENTINELS=tuple(19+i*37 for i in range(16))
CPU=K.PY
GUARD=K.ROOT/'runs/ops/cpu-sidecar-guard-20261217a'
UNIT='mmd-'+K.ID+'-score.service'
SCENE=K.ROOT/'runs/val/mmd-r4a-scene-reviewed.json'
PREPARATION_CPU_DEBIT=60
PREPARATION_WALL_DEBIT=65
SCENE_SHA='2f81b0167c74afae5fb2ae193dafdd32b49ffa26d9dcd754158fdb5207e9deb2'

def admission(permit_sha):
    K.fusion()
    K.need(Path(sys.executable)==CPU and os.getenv('CUDA_VISIBLE_DEVICES')=='' and
         not ({'MMD_GPU_LOCK_FD','MMD_QUEUE_RUN_TOKEN'} & set(os.environ)),'canonical absolute fusion in an independent CUDA-hidden E05 CPU process')
    p=K.read(K.pin(K.RUN/'score-permit.json',permit_sha))
    K.need(re.fullmatch('Sentinel_[0-9a-f]{32}',p['authorization']) and p['scope']=='FIXED_HQA_PAIRED_S0_C3_REPLACEMENT'
          and p['unit']==UNIT and p['score_source_sha256']==K.sha(Path(__file__))
          and p['original_arms_sha256']==OLD_ARMS and p['original_metrics_sha256']==OLD_METRICS and
          p['overlay_source_sha256']==OVERLAY_SOURCE and p['overlay_manifest_sha256']==OVERLAY_MAN,'approved exact dated scorer only')
    t=K.read(K.pin(K.RUN/'gpu-terminal.json',p['gpu_terminal_sha256']))
    K.need(t['outcome']=='COMPLETE' and t['exit_code']==0 and t['verified_gpu_release'] and t['cpu_seconds_complete']
         and t['pair_sha256']==K.PAIR_SHA and t['start_checkpoint_sha256']==K.CK_SHA,'incomplete actual pair')
    cg=Path('/sys/fs/cgroup')/next(x[3:].lstrip('/') for x in Path('/proc/self/cgroup').read_text().splitlines() if x.startswith('0::'))
    node=K.read(GUARD/'state.json')['units'][UNIT]
    core=p['physical_cpu']
    K.need(cg.name==UNIT and os.getenv('INVOCATION_ID') and node['cpus']==[core] and os.sched_getaffinity(0)=={core}
       and node['swap_ceiling']==int((cg/'memory.swap.max').read_text())==0
       and 0<int((cg/'memory.max').read_text())<=node['memory_ceiling']<=5*K.G,'original registered independent CPU guard')
    n,w=p['cpu_seconds'],p['wall_seconds']
    K.need(type(n) is int and type(w) is int and 60<n<=1320 and 60<w<=1440 and
          n+t['cpu_known_s']+PREPARATION_CPU_DEBIT<=K.LIMIT['cpu_s'] and
          w+t['gpu_lock_seconds']+PREPARATION_WALL_DEBIT<=K.LIMIT['wall_s'],'true remaining CPU/wall only, with conservative preparation debits')
    def timed(*a):raise TimeoutError('formal score local CPU/active-wall ceiling')
    resource.setrlimit(resource.RLIMIT_CPU,(n-1,n))
    signal.signal(signal.SIGALRM,timed);signal.signal(signal.SIGXCPU,timed)
    signal.setitimer(signal.ITIMER_REAL,w-2)
    g=K.module(K.pin(K.HOST,K.HOST_SHA),'hqa_cpu_archive_host').RuntimeGuard(lambda x:print(x,flush=True))
    start=time.monotonic()
    score_path=K.RUN/'score'
    def check():
        q=K.read(K.QUEUE);m=resource.getrusage(resource.RUSAGE_SELF)
        disk=sum(x.stat().st_size for x in score_path.rglob('*') if x.is_file())
        K.need(disk+t['disk_unique_bytes']<K.LIMIT['new_disk'],'actual preparation plus score disk envelope')
        K.need(not q.get('release_fence') and not (q.get('pause_policy') or {}).get('system') and
           not any(v['status']=='running' and v['spec'].get('gpu',True) for v in q['tasks']),
           'GPU queue must be truly released; yield to owning tasks')
        g.check()
        K.need(time.monotonic()-start<w-5 and m.ru_utime+m.ru_stime<n-5 and m.ru_maxrss*1024<=5*K.G and
               int((cg/'memory.swap.current').read_text())==0,'scorer reached signed limit')
    return p,t,check,start

def evaluate(permit_sha):
    p,t,check,start=admission(permit_sha)
    with (GUARD/'replay-heavy.lock').open('rb') as l:
        fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB); check()
        return score(p,t,check,start)

def score(p,t,check,start):
    import json
    output=K.RUN/'score';output.mkdir(mode=0o700)
    (output/'numba-cache').mkdir(mode=0o700)
    os.environ['NUMBA_CACHE_DIR']=str(output/'numba-cache')
    U=K.module(K.pin(OVERLAY_DIR/'run_a.py',OVERLAY_SOURCE),'hqa_exact_existing_fusion_replay_overlay')
    # Canonical Fusion interpreter only. The same isolated allowlist previously
    # used by A/P1/P2 validation provides frozen package bytes, not another Python.
    abi=U.select_overlay({'compat_sha256':OVERLAY_MAN})
    import numpy as np,numpy.core.multiarray as npma
    K.write(output/'fusion-compat.json',dict(python=sys.executable,prefix=sys.prefix,overlay_source=OVERLAY_SOURCE,
                 overlay_manifest=OVERLAY_MAN,packages=abi,labels_read=False))
    K.pin(CORE,CORE_SHA);sys.path[:0]=[str(CORE.parent),str(K.ROOT)]
    # The historical core imports its own module named contract. Pin that
    # dependency and restore our module alias afterward; neither file changes.
    keep=sys.modules.get('contract')
    try:
        sys.modules['contract']=K.module(K.pin(OLD_CONTRACT,OLD_CONTRACT_SHA),'hqa_original_irx_contract')
        O=K.module(CORE,'hqa_original_25route_core')
    finally:
        if keep is None:sys.modules.pop('contract',None)
        else:sys.modules['contract']=keep
    from e05_competition_eval import Box
    from postproc_eval import fuse,submit
    from r9_cpu.d2_rt_duplicates_lib import nms
    from research.r44_production.fusion import make_pool,pool_features
    K.need(Path(O.__file__).resolve()==CORE and len(O.stems)==600,'actual archived E05 loader')
    labels=[n for n,_,_ in O.streams]
    K.need(len(labels)==len(set(labels))==25 and labels.count('C3')==1,'old 25-route academic panel only')
    ix=labels.index('C3')
    _,st=K.dataset()
    B,h={},{}
    for tag in ('PLACEBO','HARD'):
        d=K.RUN/tag
        z=K.read(K.pin(d/'h600/native.receipt.json',t['h600'][tag]))
        f=K.read(K.pin(d/'fit-seal.json',t['fit'][tag]))
        K.need(z['outcome']=='HQA_H600_TWO_VIEW_COMPLETE_WITHOUT_LABELS' and z['arm']==f['arm']==tag
              and f['start_checkpoint_sha256']==K.CK_SHA and z['steps']==f['steps']==7700 and
              z['pair_sha256']==K.PAIR_SHA and not z['h600_labels_read'] and z['images']==600 and
              z['manifest_sha256']==K.H600[1] and z['image_metadata_sha256']==K.HIMAGE[1] and
              z['views']==['id','hflip'] and z['endpoint_sha256']==f['checkpoint_sha256'],'truth-free actual bank lineage')
        with gzip.open(K.pin(d/'h600/native.json.gz',z['raw_sha256']),'rt') as x: bank=json.load(x)
        K.need(list(bank)==st and all(list(v)==['id','hflip'] for v in bank.values()),'identity/ordered views')
        for group in bank.values():
            for rows in group.values():
                K.need(len(rows)<=300 and all(len(v)==6 and all(math.isfinite(x) for x in v)
                       and int(v[0])==v[0] and 0<=v[0]<12 and min(v[3:5])>0 and 0<=v[5]<=1 for v in rows),'bad native rows')
        a=O.E.unpack({s:[q for m in ('id','hflip') for q in bank[s][m]] for s in O.stems})
        B[tag]={s:nms([q for q in a[s] if q.confidence>=.001],.70) for s in O.stems}
        h[tag]=z['raw_sha256'];del bank,a
    old=K.read(K.pin(OLD/'out/metrics.json',OLD_METRICS))
    K.need(old['bank_sha256']==OLD_RAW and old['steps']==7000 and old['images']==600 and
       old['arms_sha256']==OLD_ARMS and old['status']=='FORMAL_H600_H2X_E10_AND_MATURE_POOLS' and
       K.read(OLD/'parallel-b0a60935/terminal.json')['metrics_sha256']==OLD_METRICS,'prior exact parent/same-role scores')
    allowed={('e05_competition_eval','Box'):Box,('numpy','dtype'):np.dtype,
             ('numpy.core.multiarray','scalar'):npma.scalar,('numpy._core.multiarray','scalar'):npma.scalar}
    class OldRows(pickle.Unpickler):
        def find_class(self,mo,n):
            if (mo,n) not in allowed:raise pickle.UnpicklingError(f'unrecognized pinned old scalar/Box type {mo}:{n}')
            return allowed[(mo,n)]
    with K.pin(OLD/'out/sealed-arms.pkl',OLD_ARMS).open('rb') as fd:E10=OldRows(fd).load()
    sent=[O.stems[i] for i in SENTINELS]
    with gzip.open(K.pin(K.TX/'h600/native.json.gz',OLD_RAW),'rt') as fd:
        e10raw=json.load(fd)
    K.need(list(e10raw)==st,'exact E10 archived native order')
    native0=O.E.unpack({s:[r for m in ('id','hflip') for r in e10raw[s][m]] for s in sent})
    e10={s:nms([r for r in native0[s] if r.confidence>=.001],.70) for s in sent}
    del e10raw,native0
    def ident(a):return tuple(struct.pack('!B5d',int(x.category),*x.xywh,x.confidence) for x in a)
    arms={(q,a):{} for q in POOL for a in ('HARD','PLACEBO')}
    parity={}
    for pool,total in POOL.items():
        O.switch(pool);w=O.ww.tolist()
        K.need(w[ix]==4 and sum(w)==total and set(E10[pool+'-C3'])==set(O.stems),'exact C3 x4 frozen role')
        for i,s in enumerate(O.stems):
            if i%32==0:check()
            per=[v[s] for _,v,_ in O.streams]
            wit=[per[O.ix[x]] for x in ('R6','R7')]
            def call(inputs):
                fs,kind=make_pool(fuse(inputs,.75,w),O.c4[s],O.best[s],total,O.cfg['best_weight'])
                quality=np.clip(O.heads[O.fold[s]].predict(pool_features(fs,*wit,kind,'TransferExpanded')),.001,1.)
                return submit(nms([replace(b,confidence=float(np.sqrt(b.confidence*q))) for b,q in zip(fs,quality)],.90),0)
            if s in e10:
                K.need(ident(call(per))==ident(O.refs[pool][s]),'ref label-free exact sentinel replay differs')
                K.need(ident(call(per[:ix]+[e10[s]]+per[ix+1:]))==ident(E10[pool+'-C3'][s]),
                       'E10 causal label-free exact sentinel replay differs')
                parity[pool]=parity.get(pool,0)+1
            for tag in ('HARD','PLACEBO'):arms[pool,tag][s]=call(per[:ix]+[B[tag][s]]+per[ix+1:])
    K.need(parity=={k:16 for k in POOL},'did not complete label-free baseline sentinel coverage')
    q=output/'.arms.pending'; z=output/'locked-s0.pkl'
    with q.open('xb') as f:
        pickle.dump(arms,f,protocol=5);f.flush();os.fsync(f.fileno())
    K.need(q.stat().st_size+t['disk_unique_bytes']<K.LIMIT['new_disk'],'whole approved disk ceiling')
    os.link(q,z);K.sync(output);q.unlink();K.sync(output)
    K.write(output/'prediction-seal.json',dict(sha256=K.sha(z),archive_e10=OLD_ARMS,raw_sha256=h,verified_exact_16_each_REF_and_E10=parity,truth_not_opened=True))
    check();S,gt,ws,cnt,keys=O.evaluation()
    sc=K.read(K.pin(SCENE,SCENE_SHA))['scene_groups']
    ts={sc[Path(s.replace(chr(92),'/')).stem] for s in K.pin(*K.TRAIN).read_text().splitlines() if s.strip()}
    held=[int(sc[s] not in ts) for s in O.stems]
    K.need(0<sum(held)<600,'actual held scenes'); ws=np.vstack((ws,np.asarray(held)))
    reports={}
    for pool in POOL:
        check();O.switch(pool)
        # Existing full REF arrays are the authoritative original controls
        # for the same scene bootstrap. Avoid redundant scoring of that control.
        with np.load(K.pin(REF_ARRAY_ROOT/(pool+'-REF.npz'),REF_ARRAYS[pool]),allow_pickle=False) as f:
            K.need(list(f['stems'])==O.stems and f['ap'].shape[0]==606 and
                   list(f['lengths'])==[len(O.refs[pool][x]) for x in O.stems],
                   'original full REF aggregate/archive identity')
            ref_ap=f['ap'].copy()
        v={a:S.assess_arm(c,gt,O.stems,ws,cnt,keys,None,pool+'-'+a) for a,c in
           [('E10',E10[pool+'-C3']),('HARD',arms[pool,'HARD']),('PLACEBO',arms[pool,'PLACEBO'])]}
        K.need(np.array_equal(ref_ap[0],np.asarray(old['references'][pool])),'frozen REF exact official AP changed')
        for a,r in [('E10',old['metrics'][pool+'-C3']['ap'])]:
            K.need(np.array_equal(v[a]['ap'][0],np.asarray(r)),'frozen E10/REF exact original AP did not reproduce')
        def delta(a,b):
            x,y=v[a],v[b];g=x['ap']-y['ap'];mx=x['winners']>=0;my=y['winners']>=0
            return dict(ap_delta=g[0].tolist(),scene_ci95=np.quantile(g[1:601],[.025,.975],axis=0).tolist(),
                 folds=g[601:606].tolist(),held_scene_delta=g[-1].tolist(),
                 added=(mx&~my).sum(0).tolist(),lost=(my&~mx).sum(0).tolist())
        reports[pool]=dict(arms=dict(REF=ref_ap[0].tolist(),**{a:w['ap'][0].tolist() for a,w in v.items()}),primary=delta('HARD','PLACEBO'),
                           hard_to_e10=delta('HARD','E10'),placebo_to_e10=delta('PLACEBO','E10'))
    check();K.write(output/'metrics.json',dict(outcome='COMPLETE_HQA_PAIRED_H600_S0_E05',matched_pools=reports,
       primary='macro12 mAP50–95, HARD minus same-image matched PLACEBO',never_h600_fit_or_select=True,
       held_scene_images=sum(held),true_action_exposure=t['actions'],test1000_read=False,score_wall_s=time.monotonic()-start,
       preparation_debit={'cpu_seconds':PREPARATION_CPU_DEBIT,'wall_seconds':PREPARATION_WALL_DEBIT,'gpu_seconds':0},
       exact_archived_REF_AP_array_reused_and_E10_AP_reproduced_on_all_600=True,exact_ref_and_e10_label_free_sentinel_images=parity,no_extra_scientific_veto=True))
if __name__=='__main__':
    if len(sys.argv)!=2:raise SystemExit('separate signed CPU permit only')
    evaluate(sys.argv[1])
