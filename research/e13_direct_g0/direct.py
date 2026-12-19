"""Offline one-objective control. Existing E13 selection imports only, not fitting."""
from collections import Counter
import argparse, fcntl, gzip, hashlib, importlib.util, json, os, signal, sys, time
from pathlib import Path

HOME=Path.home()/'projects/mmd'
RUN=HOME/'runs/research'
OLD=RUN/'e13-fixed-list-20261219a'
HOLDER=HOME/'runs/ops/cpu-sidecar-guard-20261217a'
SCOPE='E13_PREREGISTERED_SAME_SEAT_G0_DIRECT_IOU_NO_PREFIX'
AUTH='Sentinel_2ac20d4c2b608191915b960787eb6693'
UNIT='mmd-e13-direct-g0-20261219a.service'
LIMIT=dict(cpu_s=300,wall_s=480,ram=4<<30,disk=192<<20,swap=0,gpu=0)
PINS={
 'assets.py':'4cef65d4c5d34270ddc2af7c3b1251e5fff5ec7bd0b4f004d265f78fb9f035ff',
 'mechanism.py':'3bfd594b145f88a29d99e8fc7f731c801a63c7ba80231410deefe6ec30a4ceaa',
 'run_e13.py':'6d154445a27dc7763f7d904c560c794f19ff77e109fa1fd6fe1c14021062bdd1',
}
BEGIN=time.monotonic()

def digest(p):
    with p.open('rb') as f:
        h=hashlib.sha256()
        for x in iter(lambda:f.read(1<<20),b''):h.update(x)
    return h.hexdigest()

def match(p,h):
    if digest(p)!=h:raise RuntimeError('hash mismatch: '+str(p))
    return p

def read(p):return json.loads(p.read_text())
def canonical(d):return json.dumps(d,separators=(',',':'),allow_nan=False).encode('utf8')+b'\n'

def publish(p,d):
    tmp=p.with_suffix('.pending')
    with tmp.open('xb') as f:
        f.write(canonical(d));f.flush();os.fsync(f.fileno())
    os.link(tmp,p);tmp.unlink()

def module(p,alias):
    spec=importlib.util.spec_from_file_location(alias,p)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m

def dependencies(approval):
    for k,h in PINS.items():match(OLD/'source'/k,h)
    match(OLD/'permit.json','1bdeb503a93bb37ec04234df7c0e5b8deb52f208f3db1a06fe7d78f5db4e3a52')
    b=OLD/'result';term=read(match(b/'terminal.json',approval['old_terminal_sha256']))
    assert term['outcome']=='COMPLETE' and term['report_sha256']==approval['old_report_sha256']
    se=read(match(b/'label-free-seal.json',approval['old_seal_sha256']))
    assert se['scope']=='E13_FIXED_MATURE_ECDET_ORDINARY_BYPASS_SAME_SEAT_NO_GTGATE' and not se['read_labels_prior']
    assert se['rows_per_pool']==600 and set(se['sha'])=={'P2E2','P13E2'}
    old=match(b/'report.json',approval['old_report_sha256'])
    return se,old

def guarded(out,approval,A):
    p=approval
    assert (p['approval']==AUTH and p['scope']==SCOPE and p['unit']==UNIT and p['out']==str(out)
         and p['limits']==LIMIT and p['source_sha256']==digest(Path(__file__).resolve()))
    cp=next(x.split('::')[1] for x in Path('/proc/self/cgroup').read_text().splitlines() if x.startswith('0::'))
    cg=Path('/sys/fs/cgroup')/cp.lstrip('/')
    assert (cg.name==UNIT and os.getenv('INVOCATION_ID') and os.sched_getaffinity(0)=={6}
         and os.getenv('CUDA_VISIBLE_DEVICES')=='' and 'MMD_GPU_LOCK_FD' not in os.environ
         and int((cg/'memory.max').read_text())==LIMIT['ram'] and int((cg/'memory.swap.max').read_text())==0)
    r=read(HOLDER/'state.json')['units'][UNIT]
    assert (r['cpus'],r['memory_ceiling'],r['swap_ceiling'])==([6],LIMIT['ram'],0)
    root=module(match(A.HOST,A.HOST_SHA),'g0_unchanged_host_guard')
    host=root.RuntimeGuard(lambda obj:print(canonical(obj).decode(),flush=True))
    last=-1.
    def check(guard=True):
        nonlocal last
        t=time.monotonic()
        r0=dict(s.split() for s in (cg/'cpu.stat').read_text().splitlines())
        s=dict(cpu_s=int(r0['usage_usec'])/1e6,wall_s=t-BEGIN,
               peak_bytes=int((cg/'memory.peak').read_text()),
               swap=int((cg/'memory.swap.current').read_text()),
               disk_bytes=sum(p.stat().st_size for p in out.glob('*') if p.is_file()))
        if guard:
            if t-last>5:
                q=read(HOME/'runs/ops/training-queue/state.json')
                if q.get('release_fence') or any(x['status']=='running' for x in q['tasks']):
                    raise RuntimeError('not an admitted GPU/FIFO coexistence scope')
                last=t
            host.check()
            if s['cpu_s']>=LIMIT['cpu_s']-10 or s['wall_s']>=LIMIT['wall_s']-10 or s['swap'] or s['disk_bytes']>=LIMIT['disk']-(8<<20):
                raise TimeoutError('original resource protection or G0 time cap')
        return s
    return check

def choices(M,cand,witness,prefix):
    # The sole research change: the direct objective lacks covered(w,S).
    if not witness:return 0,0,True
    sims=M.ious(witness,cand)
    bits=M.TS<=sims[:,:,None]
    direct=bits.sum(axis=(0,2))
    covered=M.ious(witness,prefix).max(axis=1,initial=0.)
    residual=((covered[:,None,None]<M.TS) & bits).sum(axis=(0,2))
    return int(direct[1]>direct[0]),int(residual[1]>residual[0]),bool(direct[0]==direct[1])

def one_frame(M,z,seats,rf,lt,box,submit,valid,stats):
    assert set(z)==set(M.ARMS)
    sizes={len(z[n]) for n in M.ARMS[1:]};assert len(sizes)==1 and max(sizes)<=100
    A,O,C,G,P=(z[k] for k in M.ARMS)
    p=[tuple(r[0:1]+r[5:6]) for r in O]
    assert all([tuple(r[0:1]+r[5:6]) for r in k]==p for k in (C,G,P))
    positions=[i for i,(o,c) in enumerate(zip(O,C,strict=True)) if o!=c]
    assert len(positions)==len(seats)==len({x[0] for x in seats})
    assert len({x[1] for x in seats})==len(seats)==len({x[2] for x in seats})
    assert all(G[j]==P[j]==O[j] for j in range(len(O)) if j not in positions)
    if not positions:return G.copy(),[]
    R=M.witnesses(A,rf);L=M.witnesses(A,lt)
    made=G.copy();actions=[]
    for i,(j,oi,ci,g,perm) in zip(positions,seats,strict=True):
        assert (0<=j<len(A) and min(oi,ci)>=0 and g in (0,1) and perm in (0,1)
             and O[i][0]==C[i][0]==A[j][0] and O[i][5]==C[i][5]==.03*A[j][5]
             and valid(box(O[i])) and valid(box(C[i]))
             and G[i]==(C[i] if g else O[i]) and P[i]==(C[i] if perm else O[i]))
        w=[b[j] for b in (R,L) if j in b]
        g0,old,tie=choices(M,[O[i],C[i]],w,G[:i])
        assert old==g,('frozen G geometry does not reproduce',j)
        made[i]=C[i] if g0 else O[i]
        stats['G_CTX']+=g;stats['G0_CTX']+=g0
        stats['G0_tie_ORDINARY']+=int(tie)
        stats['G_ORD_to_G0_CTX']+=int(g==0 and g0==1)
        stats['G_CTX_to_G0_ORD']+=int(g==1 and g0==0)
        stats['decision_disagreements']+=int(g!=g0)
        stats['actual_seats']+=1
        actions.append([i,j,oi,ci,g,g0])
    assert [box(r) for r in made]==submit([box(r) for r in made],0)
    return made,actions

def generate(dst,A,M,se,check):
    import numpy as np
    from e05_competition_eval import Box,valid_box,IOU_THRESHOLDS
    from postproc_eval import submit
    assert tuple(M.TS)==tuple(IOU_THRESHOLDS) and se['source_bank']==A.KNOWN
    box=lambda r:Box(int(r[0]),tuple(r[1:5]),float(r[5]))
    sc,stems=A.canonical()
    rf,lt=A.actual_witnesses(stems,box,np)
    final={}
    for pool in M.POOLS:
        st=check(); stats=Counter(dict(actual_seats=0,decision_disagreements=0,G_CTX=0,G0_CTX=0,
            G_ORD_to_G0_CTX=0,G_CTX_to_G0_ORD=0,G0_tie_ORDINARY=0))
        source=OLD/'result'/f'{pool}-sealed.jsonl.gz'
        src_hash=se['sha'][pool];match(source,src_hash['sha256'])
        fp=dst/f'{pool}-G0-noGT.jsonl.gz'
        hh={a:hashlib.sha256() for a in (*M.ARMS,'G0')};i=0
        with gzip.open(source,'rt') as fin,gzip.open(fp,'wb',compresslevel=1) as fout:
            for i,line in enumerate(fin,1):
                s,z,seats=json.loads(line);assert stems[i-1]==s
                out,u=one_frame(M,z,seats,rf[s],lt[s],box,submit,valid_box,stats)
                for a,r in {**z,'G0':out}.items():hh[a].update(canonical(r))
                fout.write(canonical([s,out,u]))
                if i%30==0:check()
                if i==30:
                    r=check();rem=1170 if pool==M.POOLS[0] else 570
                    # setup/hash are already charged; 40 s reserved for the remaining two E05 scores.
                    cpu=r['cpu_s']+(r['cpu_s']-st['cpu_s'])*1.20*(rem/30)+40
                    wall=r['wall_s']+(r['wall_s']-st['wall_s'])*1.20*(rem/30)+60
                    publish(dst/f'{pool}-prefix30.json',dict(cpu_forecast_s=cpu,wall_forecast_s=wall,
                            observed=stats,resources=r,opened_labels=False))
                    if cpu>=LIMIT['cpu_s'] or wall>=LIMIT['wall_s']:
                        raise TimeoutError('frozen first-30 fairness forecast')
        assert i==600 and all(hh[a].hexdigest()==src_hash['outputs'][a] for a in M.ARMS)
        assert stats['decision_disagreements']==stats['G_ORD_to_G0_CTX']+stats['G_CTX_to_G0_ORD']
        assert stats['G0_CTX']-stats['G_CTX']==stats['G_ORD_to_G0_CTX']-stats['G_CTX_to_G0_ORD']
        assert stats['actual_seats']==se['action_census'][pool].get('sat_menu_positions',0)
        assert stats['G_CTX']==se['action_census'][pool].get('G_CONTEXT_positions',0)
        with fp.open('rb') as f:os.fsync(f.fileno())
        dg=hh['G0'].hexdigest()
        final[pool]=dict(prediction_lines_sha256=dg,out_sha256=digest(fp),old_bank_sha256=src_hash['sha256'],
            rows=600,decision_census=dict(stats),identity_equal=[a for a in M.ARMS if dg==hh[a].hexdigest()])
    return sc,stems,final

def evaluate(out,sc,stems,se,old_report,check):
    import r38_r39_evaluate as E
    from e05_competition_eval import score_competition
    past=read(old_report);assert past['outcome']=='COMPLETE_E1_E3'
    assert past['seal_sha256']==digest(OLD/'result/label-free-seal.json')
    results={};gt=None
    for pool,v in se.items():
        check();a=past['pool'][pool]['arms'];b=v['identity_equal']
        if b:
            # Same canonical rows in the same image order: prior scores are exact.
            q=a[b[0]]
            g0=q['overall_percent'];truth_opened=False
            via='SEALED_IDENTICAL_EXISTING_E05_'+b[0]
        else:
            if gt is None:gt,_=E.truth_inputs(HOME,sc,stems)
            rows={}
            with gzip.open(match(out/f'{pool}-G0-noGT.jsonl.gz',v['out_sha256']),'rb') as f:
                for line in f:
                    s,p,_=json.loads(line);rows[s]=p
            assert list(rows)==stems
            g0=100*score_competition(gt,E.unpack(rows))['mAP50-95'];truth_opened=True
            via='ONE_NEW_E05_G0_ONLY'
        g=a['G']['overall_percent']
        results[pool]=dict(G_mAP_percent=g,G0_mAP_percent=g0,G_minus_G0_pp=g-g0,
            scores_G0_via=via,labels_read_for_G0=truth_opened,**v['decision_census'])
    return results

def execute(p,out):
    os.chdir(HOME);sys.path.insert(0,str(HOME))
    A=module(match(OLD/'source/assets.py',PINS['assets.py']),'g0_old_e13_assets')
    M=module(match(OLD/'source/mechanism.py',PINS['mechanism.py']),'g0_old_e13_mechanism')
    match(HOME/'e05_competition_eval.py',A.E05_SHA);match(HOME/'postproc_eval.py',A.SUBMIT_SHA)
    match(HOME/'r38_r39_evaluate.py','61e0d885e80a6ce34c42b11be99423a449147b0a2c64ecc4449d32614eaf3f40')
    assert out.is_absolute() and not out.exists() and out.parent.is_relative_to(RUN)
    with (HOLDER/'replay-heavy.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        p=read(p);check=guarded(out,p,A)
        old_seal,old_report=dependencies(p);check();out.mkdir(mode=0o700)
        def stop(*_):raise InterruptedError('systemd bounded CPU service interrupted')
        signal.signal(signal.SIGXCPU,stop);signal.signal(signal.SIGTERM,stop)
        try:
            sc,stems,s=generate(out,A,M,old_seal,check)
            seal=out/'label-free-seal.json'
            publish(seal,dict(scope=SCOPE,old_E13_seal=p['old_seal_sha256'],
                              frozen_pools=s,labels_read_prior=False))
            r=evaluate(out,sc,stems,s,old_report,check)
            pub=out/'report.json'
            publish(pub,dict(outcome='COMPLETE_E13_G0',pools=r,resources=check(),
                old_E13_G_report_sha256=digest(old_report),label_free_seal_sha256=digest(seal),
                no_test1000=True,no_GPU=True,no_WBF=True,no_head_or_threshold_fit=True))
            publish(out/'terminal.json',dict(outcome='COMPLETE',report_sha256=digest(pub),resources=check(False)))
        except BaseException as e:
            publish(out/'terminal.json',dict(outcome='ENGINEERING_OR_RESOURCE_STOP',error=repr(e),
                no_effect_conclusion=True,resources=check(False)))
            raise

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--permit',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();execute(a.permit,a.out)
