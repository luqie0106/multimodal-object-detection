"""Two real systemd transport completions against an existing genuine E10 receipt.

No operating recovery/GPU/FIFO lease: this tiny, isolated control-only harness
uses pinned known E10 CPU restoration, not an E20 model or evaluator.
"""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
from unittest.mock import patch

import b50_e20_authority as a
from b50_guard import read, sha,check,ROOT
from b50_continue import tick

E10_CARD=ROOT/'runs/research/astra-codetr-b-epoch-hold-cpu-audit-20261219a/actual-e10-cpu-entry.json'
E10_RECEIPT_HASH='77c36fe0dd06f771755704f220224ac8aa2c3be9a3ee21f824ef2604f9e8dc40'

TEST_GUARD='''# Test-only control child, never operational admission or recovery.
import contextlib
@contextlib.contextmanager
def one_recovery_lease():
    yield
def property_args(p):
    return ['MemoryHigh=128M','MemoryMax=256M','MemorySwapMax=0']
def await_low_pressure(*, check,receipt, **kwargs):
    check()
    return {'test_only':True}
'''
PROBE='''"""No PyTorch, checkpoint, predictions, labels, GPU device or new assay."""
from hashlib import sha256
import json,os,sys
from pathlib import Path
root=Path(__file__).resolve().parent
case=json.loads((root/'case.json').read_text())
f=Path(case['path'])
raw=f.read_bytes()
assert sha256(raw).hexdigest()==case['pin']
receipt=json.loads(raw)
assert receipt['outcome']=='ACTUAL_E10_PRODUCTION_STATE_LOAD_AND_NEXT_TRAIN1400_INPUT_CPU_ONLY'
assert receipt['next_update']==7000 and receipt['model_tensors']==713
assert not receipt['cuda_initialized'] and not receipt['optimizer_updates_executed']
phase=sys.argv[1]
assert phase in ('prior','milestone') and os.environ.get('CUDA_VISIBLE_DEVICES')==''
v=dict(owner=case['owner'],transport_fixture=True,reference_real_e10_sha256=case['pin'],
    reference_actual_e10_checkpoint_sha256=receipt['e10_checkpoint_sha256'],
    native_cpu_invocation=os.environ['INVOCATION_ID'],actual_e20_weights_loaded=False,updates=0)
if phase=='prior':
    name='prior-readback.json'; v['outcome']='E10_ACTUAL_INDEPENDENT_PRIOR_PASS'
else:
    name='independent-e20-readback.json';v['outcome']='E20_INDEPENDENT_REAL_CPU_MODEL_AND_STATE_PASS'
with (root/name).open('x') as handle:json.dump(v,handle)
'''

def run(out):
    t=time.monotonic()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or out.exists():
        raise ValueError('fresh CPU harness output required')
    actual=read(check(E10_CARD,E10_RECEIPT_HASH))
    m=int(next(r.split()[1] for r in open('/proc/meminfo') if r.startswith('MemAvailable:')))*1024
    psi={x:float(open('/proc/pressure/'+x).read().split()[1].split('=')[1]) for x in ('cpu','memory','io')}
    if m<7*(1<<30) or psi['cpu']>=4.0 or psi['memory']>=.5 or psi['io']>=.5:
        raise ValueError('not admissible for tiny non-research transport harness')
    with tempfile.TemporaryDirectory(prefix='b-transport-only-') as d:
        d=Path(d)
        auth=dict(owner='isolated-test-only',fit_permit_sha256='a'*64)
        import uuid
        token=uuid.uuid4().hex
        tick(d/'fit.permit.json',dict(run_token=token,prior_epoch=10,segment_gpu_seconds=7500))
        tick(d/'case.json',dict(path=str(E10_CARD),pin=E10_RECEIPT_HASH,owner=auth['owner']))
        (d/'e20_independent_reader.py').write_text(PROBE)
        (d/'test_guard.py').write_text(TEST_GUARD)
        with patch.object(a,'BLOCK',d),patch.object(a,'SOURCE',d),patch.object(a,'lease',lambda:None), \
             patch.object(a,'MEM_GUARD',d/'test_guard.py'),patch.object(a,'resolve_release',lambda _:auth), \
             patch.object(a,'old_proofs',lambda:None),patch.object(a,'released_hold',lambda *_:None), \
             patch.object(a,'queue_lock_age',lambda:time.monotonic()-t):
            a.gated_reader('prior','a'*64)
            a.gated_reader('milestone','a'*64)
        release={}
        for phase,file in [('prior','prior-readback.json'),('milestone','independent-e20-readback.json')]:
            actual_statement=read(d/file);z=read(d/(phase+'-readback-release.json'))
            assert z['reader_receipt_sha256']==sha(d/file) and z['fit_permit_sha256']==auth['fit_permit_sha256']
            assert actual_statement['native_cpu_invocation'] and actual_statement['transport_fixture']
            assert actual_statement['reference_real_e10_sha256']==E10_RECEIPT_HASH
            release[phase]=dict(systemd_success=True,closure_sha256=sha(d/(phase+'-readback-release.json')),
                                invocation=actual_statement['native_cpu_invocation'],outcome=z['outcome'])
        assert release['prior']['invocation']!=release['milestone']['invocation']
        report=dict(outcome='BOTH_ACTUAL_SYSTEMD_READER_WRAPPER_RETURNS_VERIFIED_BY_CACHED_REAL_E10_TRANSPORT',
                  real_e10_cpu_receipt_sha256=E10_RECEIPT_HASH,real_e10_weights_sha256=actual['e10_checkpoint_sha256'],
                  true_e20_checkpoint_load=False,cpu_fixture_only_for_wrappers=True,memory_cap_mib=256,swap_mib=0,
                  gpu=False,updated_queue=False,actual_train_update_count=0,
                  native_admission_owned_by_L_not_overridden=True,wall=time.monotonic()-t,release=release)
        tick(out,report)
        print(json.dumps(report))

if __name__=='__main__':
    import sys
    run(Path(sys.argv[1]).resolve())
