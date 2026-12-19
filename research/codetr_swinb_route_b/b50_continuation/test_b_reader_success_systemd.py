"""Isolated TX regression for real b50 authority CPU reader-success branches.

No GPU or FIFO lease is acquired; a test clock explicitly substitutes for the
absent queue. The prior child is the true E10 reader and authentic systemd.
The milestone child only exercises receipt closure against that prior witness.
"""
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from unittest.mock import patch

import b50_e20_authority as a
from b50_guard import read, sha

FIXTURE='''"""Isolated positive transport fixture, not an E20 checkpoint reader."""
import json,os,sys
from pathlib import Path
from b50_continue import tick
from b50_guard import check,read
assert sys.argv[1:] == ['milestone'] and os.environ.get('CUDA_VISIBLE_DEVICES')==''
own=Path(__file__).resolve().parent
contract=read(own/'fixture.json')
x=read(check(Path(contract['real_prior']),contract['real_prior_sha256']))
assert x['outcome']=='E10_ACTUAL_INDEPENDENT_PRIOR_PASS' and x['clock']['global_updates']==7000
tick(own/'independent-e20-readback.json',dict(outcome='E20_INDEPENDENT_REAL_CPU_MODEL_AND_STATE_PASS',
    owner=x['owner'],fixture_only=True,real_prior_sha256=contract['real_prior_sha256'],
    inv=os.environ['INVOCATION_ID'],train_updates=0))
'''

def run(pin):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or '-hold-verify-' not in a.ID:
        raise ValueError('CPU audit only; never use intended production run folder')
    auth=a.resolve_release(pin)
    permit=read(a.BLOCK/'fit.permit.json')
    path=a.BLOCK/'prior-readback.json'
    prior_rel=a.BLOCK/'prior-readback-release.json'
    if any(x.exists() for x in (path,prior_rel)):raise ValueError('new isolated once-only audit')
    t=time.monotonic()
    native_run=a.subprocess.run
    def audit_limited_systemd(cmd,*args,**kwargs):
        if cmd and cmd[0]=='systemd-run':
            # Independent audit can use strictly less RAM than the operational guard.
            cmd=['MemoryMax=1342177280' if v.startswith('MemoryMax=') else
                 'MemoryHigh=1073741824' if v.startswith('MemoryHigh=') else v for v in cmd]
        return native_run(cmd,*args,**kwargs)
    # Retain real guard/source/reader/systemd; substitute absent queue/lease only and lower the audit memory cap.
    clock=lambda:time.monotonic()-t
    with patch.object(a,'lease',lambda:None),patch.object(a,'queue_lock_age',clock),patch.object(a.subprocess,'run',audit_limited_systemd):
        a.gated_reader('prior',pin)
    p=read(path);r=read(prior_rel)
    assert r['reader_receipt_sha256']==sha(path) and p['clock']['global_updates']==7000
    assert r['fit_permit_sha256']==auth['fit_permit_sha256'] and p['native_cpu_invocation']
    with tempfile.TemporaryDirectory(prefix='b-reader-fixture-',dir=a.BASE) as tmp:
        d=Path(tmp)
        (d/'e20_independent_reader.py').write_text(FIXTURE)
        fixture=dict(real_prior=str(path),real_prior_sha256=sha(path))
        (d/'fixture.json').write_text(json.dumps(fixture))
        # Use distinct temporary scope so fake milestone can NEVER become operational fit/H600 evidence.
        a.tick(d/'fit.permit.json',permit)
        old=os.environ.get('PYTHONPATH')
        env_path=str(a.SOURCE) if not old else str(a.SOURCE)+':'+old
        def retained_systemd(cmd,*args,**kwargs):
            if not cmd or cmd[0]!='systemd-run':return audit_limited_systemd(cmd,*args,**kwargs)
            cmd=list(cmd)
            j=next(i for i,n in enumerate(cmd) if n.startswith('--setenv=PYTHONPATH='))
            cmd[j]+=':'+env_path
            return audit_limited_systemd(cmd,*args,**kwargs)
        with patch.object(a,'BLOCK',d),patch.object(a,'SOURCE',d),patch.object(a,'lease',lambda:None), \
             patch.object(a,'resolve_release',lambda _:auth),patch.object(a,'released_hold',lambda *_:None), \
             patch.object(a,'queue_lock_age',clock),patch.object(a.subprocess,'run',retained_systemd):
            a.gated_reader('milestone',pin)
        mpath=d/'independent-e20-readback.json'; m=read(mpath); mr=read(d/'milestone-readback-release.json')
        assert m['fixture_only'] and m['train_updates']==0 and mr['reader_receipt_sha256']==sha(mpath)
        assert mr['fit_permit_sha256']==auth['fit_permit_sha256'] and m['inv']!=p['native_cpu_invocation']
        report=dict(real_prior_outcome=r['outcome'],real_prior_sha256=sha(path),
                    real_prior_release_sha256=sha(prior_rel),prior_cpu_invocation=p['native_cpu_invocation'],
                    positive_milestone_systemd_wrapper_passed=True,milestone_fixture_invocation=m['inv'],
                    milestone_wrapper_input_is_fixture=True,actual_e20_available=False,
                    one_test_clock_used_no_queue_lock=True,no_queue_writes=True,no_GPU=True,
                    audit_memory_cap_bytes=1342177280)
        a.tick(a.BASE/'wrapper-success-audit.json',report)
        print(json.dumps(report))

if __name__=='__main__':
    run(sys.argv[1])
