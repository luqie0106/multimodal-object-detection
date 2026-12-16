"""Two explicit RF2/IRX dependents for TX's existing serial_queue worker.

No scheduling authority of its own; these programs are ordinary FIFO stages.
The wrappers log expected blocked/skipped exits as terminal decisions (unix 0);
a wrapper's FIFO status=done is never evidence of child success.
"""
import fcntl
import hashlib
import json
import os
import subprocess as sp
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT=Path.cwd()
A=ROOT/'runs/research/rf2-a-to-f-20261216a'
AUNIT='mmd-rf2-a-to-f-20261216a.service'
AINV='c4ad4c4462b8462b8f257be12c44f572'
I=ROOT/'runs/production/irx-realpair-hs-20261216a'
IUNIT='mmd-irx-realpair-hs-20261216a.service'
F=ROOT/'runs/research/rf2-full-after-irx-20261216a'
FUNIT='mmd-rf2-full-after-irx-20261216a.service'
P=ROOT/'runs/ops/training-queue/rf2-irx-serial-20261216a'
MODEL_SOURCE='af2e77b3fa1276154eba1d060e4e665cf70e7624'
ANCHOR='4c40c712141d2b979ea98515d959c297d7e3f609cf71314f42cab1250ec5473a'
LOCK=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
APPROVAL='Sentinel_078f82840b1081918ea2fd7148d8920c'
GATES={'point','two_pos_intervals','four_folds','mAP10',*(k+f'_{i}' for i in range(2) for k in ('AP50_safe','AP95_safe','Strict_sum'))}
assert ROOT == Path.home()/'projects/mmd'

def read(p):return json.loads(p.read_text())
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for v in iter(lambda: f.read(2**20),b''):h.update(v)
    return h.hexdigest()
def write(p,r):
    t=p.with_suffix('.tmp')
    with t.open('w') as f:
        json.dump(r,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
    t.replace(p)
    fd=os.open(p.parent,os.O_RDONLY)
    try: os.fsync(fd)
    finally: os.close(fd)
def show(u):
    line=sp.check_output(['systemctl','--user','show',u,'-p','LoadState','-p','ActiveState',
                          '-p','SubState','-p','MainPID','-p','ExecMainCode','-p','ExecMainStatus',
                          '-p','Result','-p','InvocationID'],text=True,timeout=8)
    return dict(v.split('=',1) for v in line.splitlines() if '=' in v)
def no_running(x):
    return x.get('MainPID')=='0' and x.get('ActiveState') in {'inactive','failed'}
def release():
    with LOCK.open('r+') as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            assert not sp.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True,timeout=6).strip()
        finally: fcntl.flock(fd,fcntl.LOCK_UN)
def one(rows,key,**match):
    found=[row for row in rows if row['event']==key and all(v==row.get(k) for k,v in match.items())]
    assert len(found)==1,(key,match,len(found))
    return found[0]

def strict_verdict(report):
    g=report['checks']
    assert set(g)==GATES and all(type(x) is bool for x in g.values())
    assert report['verdict'] in ('PASS','STOP') and ((report['verdict']=='PASS')==all(g.values()))
    return all(g.values())

def seal_a(wait=False):
    # Every event is on a complete newline; process may be writing new trailing bytes.
    def lines():
        data=(A/'run.jsonl').read_text()
        return [json.loads(x) for x in data.split('\n')[:-1] if x]
    rows=lines();head=one(rows,'takeover',source=MODEL_SOURCE,unit=AUNIT)
    expiry=datetime.fromisoformat(head['utc'].replace('Z','+00:00')).timestamp()+130*60+60
    while wait and not any(z['event']=='terminal' for z in rows) and time.time()<expiry:
        time.sleep(15); rows=lines()
    last=one(rows,'terminal',stage='A')
    live=show(AUNIT)
    # log finalization precedes systemd collection by one short process exit.
    for _ in range(6):
        if no_running(live):break
        time.sleep(1);live=show(AUNIT)
    assert no_running(live),live
    assert live.get('InvocationID','') in ('',AINV,'0'*32),live
    assert (A/'src/OWNER').read_text().startswith(APPROVAL+' DEFERRED:')
    assert not any(z['event']=='F_gate_pass' or z.get('stage')=='F' for z in rows)
    assert all(one(rows,'stage_exit',name=k)['exit_code']==0 for k in ('base','A-train','B-export','B-score'))
    one(rows,'A_complete')
    gpu=one(rows,'gpu_released',phase='A')['gpu_lock_s']
    assert gpu<=105*60 and last['cpu_s']<=165*60 and last['wall_s']<=130*60 and last['memory_peak']<=9*2**30 and last['disk_bytes']<=4*2**30
    rep=read(A/'result.json'); ok=strict_verdict(rep)
    if last['exit_code']!=0:
        # Superseding OWNER guard deliberately rejects immediate Full from old A
        # process. No other failing stop reason can stand for a valid A terminal.
        trace=(A/'service.log').read_text()
        assert ok and last['status']=='ENGINEERING_STOP'
        assert one(rows,'stop',stage='A')['error']=='AssertionError()'
        assert 'line 117, in <module>' in trace and "SRC/'OWNER').read_text()" in trace
    else:
        assert last['status']==('A_PASS_F_RESOURCE_STOP' if ok else 'A_STOP_NO_F')
    rec=read(A/'A/complete.json'); q=rec['counts']
    assert rec['epochs']==50 and q['accumulation_boundaries']==2200
    assert q['successful_optimizer_updates']==q['ema_updates']>0 and q['ema_updates']+q['amp_skips']==2200
    ck=A/'A/last.ckpt'
    assert ck.is_file() and ck.stat().st_size and ck==Path(rec['checkpoint'])
    assert read(A/'A/admission.json')['passed'] is True
    if wait: assert sha(ck)==rec['sha']
    b=read(A/'A/B.json')
    assert b['images']==700 and 0<b['rows']<=210000
    assert (A/'A/B.json.gz').stat().st_size>0
    if wait: assert sha(A/'A/B.json.gz')==b['sha']
    return dict(verdict=rep['verdict'],checks=rep['checks'],checkpoint_sha256=rec['sha'],B_candidate_sha256=b['sha'],
                result_sha256=sha(A/'result.json'),run_sha256=sha(A/'run.jsonl'),
                terminal=last,gpu_lock_s=gpu,unit_status=live)

def irx_ok(child):
    assert child['status']=='CHILD_EXITED' and child['exit_code']==0
    assert child['unit']==IUNIT and child['unit_status_after']['MainPID']=='0' and child['unit_status_after']['ActiveState']=='inactive'
    p=I/'complete.json';rec=read(p)
    assert p.stat().st_mtime >= child['begun']
    assert rec['status']=='complete' and rec['exit_code']==0 and rec['anchor_sha256']==ANCHOR and rec['anchor_exact'] is True
    assert rec['images']==1000 and len(rec['zip_sha256'])==64 and int(rec['zip_sha256'],16)>0
    z=Path(rec['zip_path']).resolve()
    assert z.is_relative_to(I.resolve()) and z.name=='results.zip' and z.stat().st_size>0
    assert rec['crc_pass'] is True and rec['classes']==12 and 0<rec['max_rows']<=100
    assert rec['gpu_lock_released'] is True and rec['submitted'] is False and rec['no_test_training'] is True
    resource=rec['resources']
    assert 0<resource['cpu_core_seconds']<=1440 and 0<=resource['gpu_lock_seconds']<=600
    assert 0<resource['service_wall_seconds']<=1920 and resource['memory_peak_bytes']<=8*2**30
    assert resource['disk_bytes']<=int(1.5*2**30)
    assert rec['A_handoff']==read(I/'source/handoff.json')
    assert rec['source_sha256']==sha(I/'source/SHA256SUMS')
    assert child.get('complete_sha256') in (None,sha(p))
    return dict(receipt_sha256=sha(p),zip_sha256=rec['zip_sha256'],zip_bytes=z.stat().st_size)

def child_task(unit,cmd):
    assert cmd[0:3]==['systemd-run','--user','--wait'] and ('--unit='+unit in cmd)
    # Closed on duplicate transient activation or stale produced directories.
    assert show(unit).get('LoadState')=='not-found'
    begun=time.time()
    code=sp.run(cmd,timeout=(350*60 if unit==FUNIT else 40*60)).returncode
    after=show(unit)
    return dict(status='CHILD_EXITED',unit=unit,exit_code=code,begun=begun,ended=time.time(),unit_status_after=after)

def fifo_stage(key):
    out=P/(key+'.gate.json')
    once=P/(key+'.invoked')
    # FIFO recovers once with same argv. Recovery can re-check an already finished
    # gate receipt but may never submit another child after an interruption.
    if out.exists():print(out.read_text(),flush=True);return
    try:
        with once.open('x') as receipt:receipt.write(datetime.now(timezone.utc).isoformat()+'\n')
    except FileExistsError:
        write(out,dict(status='INTERRUPTED_NO_RETRY',child_started_unknown=True))
        return
    try:
        if key=='irx':
            a=seal_a(wait=True)
            write(P/'A-sealed.json',a)
            release()
            spec=read(P/'irx.systemd.json')
            assert spec['path']==str(I) and not (I/'complete.json').exists()
            assert sha(I/'source/run.py')==read(P/'irx.admitted.json')['source_sha256']
            write(I/'source/handoff.json',dict(run=I.name,recipe='IRX Real-Real x2; single HS',
                  rules_checked=True,A_result_sha256=a['result_sha256'],A_log_sha256=a['run_sha256']))
            child=child_task(IUNIT,spec['argv'])
            write(P/'irx.child.json',child)
            evidence=irx_ok(child)
            write(out,dict(status='IRX_VERIFIED',**evidence))
        else:
            a=seal_a()
            sealed=read(P/'A-sealed.json')
            assert a['result_sha256']==sealed['result_sha256'] and a['run_sha256']==sealed['run_sha256']
            if a['verdict']!='PASS':
                write(out,dict(status='SKIPPED_A_SCIENCE_STOP',checks=a['checks']))
                return
            i=read(P/'irx.gate.json')
            assert i['status']=='IRX_VERIFIED'
            assert {k:v for k,v in i.items() if k!='status'}==irx_ok(read(P/'irx.child.json'))
            assert a['terminal']['wall_s']+310*60<=440*60
            assert a['terminal']['cpu_s']+420*60<=585*60
            assert a['gpu_lock_s']+282*60<=387*60
            release()
            spec=read(P/'full.systemd.json')
            assert spec['path']==str(F) and not (F/'F/last.ckpt').exists()
            child=child_task(FUNIT,spec['argv'])
            write(P/'full.child.json',child)
            assert child['exit_code']==0
            r=read(F/'F/complete.json')
            assert r['epochs']==50 and r['counts']['accumulation_boundaries']==6250
            write(out,dict(status='FULL_COMPLETE_NO_PRODUCTION',checkpoint=r['checkpoint'],checkpoint_sha256=r['sha']))
    except Exception as err:
        write(out,dict(status='BLOCKED_NO_DEPENDENT',error=repr(err),no_automatic_retry=True))
    finally:
        print(out.read_text(),flush=True)

if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('irx','full')
    fifo_stage(sys.argv[1])
