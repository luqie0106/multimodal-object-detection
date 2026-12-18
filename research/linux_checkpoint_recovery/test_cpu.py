from copy import deepcopy
from dataclasses import asdict
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from recovery import (Blocked, Identity, Meter, classify, inherited_lock, latest,
                      record_exception, seal_checkpoint, seal_restored, supervise, verify_restored)
from linux_readback import Headroom, bounded_health, enroll, terminal

JOB=Identity('cpu-fixture','a'*64,20)
INV='b'*32

class OutOfMemoryError(RuntimeError):pass
class AcceleratorError(RuntimeError):pass


def ck(update):
    return dict(identity=asdict(JOB),cursor=dict(update=update,next_epoch=2,next_microbatch=0),
                pending_accumulation=0,state_sha256={k:'c'*64 for k in
                     ('model','optimizer','scheduler','rng','sampler','scaler','ema')},lrs=[1e-6,2e-6],next_lrs=[1.1e-6,2.2e-6])


def fake_term(claim,raw=1,**kw):
    return dict(unit=claim['unit'],invocation=INV,invocation_matched=True,raw_exit_code=raw,
          result='success' if raw==0 else 'exit-code',signal=None,terminal=True,kill_mode='control-group',
          main_pid=0,control_pid=0,owned_remaining_pids=0,cgroup_empty_verified=True,
          accounting_complete=True,completion_artifact_verified=True)|kw


def fake_evidence(c,done=False):
    x=dict(run=asdict(JOB),attempt=c['attempt'],nonce=c['nonce'],invocation=INV)
    if done:return x|dict(schema='mmd-worker-complete-v1',completed_update=20,artifact_sha256='d'*64)
    return x|dict(schema='mmd-worker-failure-v1',completed_update=10,
                  kind='TYPED_CUDA_OOM',exception='OutOfMemoryError',detail='CUDA out of memory. Tried staging')


class Proofs(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.p=Path(self.tmp.name);self.cp=self.p/'ckpt';self.cp.mkdir()

    def make(self,update=9,w=None):
        return seal_checkpoint(self.cp,JOB,lambda f:f.write(json.dumps(w or ck(update)).encode()),json.load)

    def cases(self, *, sequence, approved=True, modified=None, left=Meter(100,100,100),
              ready=None, meter=True, cursor=10, health_floor=Meter(10,10,10), owner_stop=False, restore=True):
        issued=[]; ends={}; spent=Meter(20,20,20); h=[]; locks=[]
        def launch(claim,rem,old):
            nonlocal spent
            a=claim['attempt']; assert a==len(issued)
            if old:
                verify_restored(old,ck(9),JOB)
                self.assertEqual(old['witness']['next_lrs'],ck(9)['next_lrs'])
                if restore:seal_restored(self.p/'restored.json',old,ck(9),JOB,claim,INV)
            if meter:spent=spent.plus(Meter(15,20,20))
            d=fake_term(claim,sequence[a]);issued.append((claim,rem,old));ends[a]=d
            if modified and a in modified:d.update(modified[a])
            return d
        def check_health():
            h.append(len(h));return {'ready':(True if ready is None else ready[h[-1]])}
        def fail(c): return fake_evidence(c)|{'completed_update':cursor}
        d=supervise(self.p,JOB,approved,lock=lambda:locks.append(1),budget=lambda:(spent,left),
                 remaining_floor=health_floor,stop_requested=lambda:owner_stop,health=check_health,
                 run_child=launch,read_failure=fail,read_complete=lambda c:fake_evidence(c,True),
                 read_restored=lambda _:json.loads((self.p/'restored.json').read_text()) if (self.p/'restored.json').exists() else None,
                 checkpoint_directory=self.cp,inspect_native=json.load)
        return d,issued,h,locks

    def test_zero_after_retry_without_bound_restore_is_not_success(self):
        self.make();d,issued,_,_=self.cases(sequence=[1,0],restore=False)
        self.assertEqual((d['outcome'],d['exit_code'],len(issued)),('ENGINEERING_STOP',1,2))

    def test_genuine_process_codes(self):
        cmd=[sys.executable,'-c']
        self.assertEqual(subprocess.run(cmd+['raise SystemExit(0)']).returncode,0)
        self.assertEqual(subprocess.run(cmd+['raise SystemExit(42)']).returncode,42)
        self.assertEqual(subprocess.run(cmd+['import os,signal;os.kill(os.getpid(),signal.SIGTERM)']).returncode,-15)
        d,run,_,_=self.cases(sequence=[0]);self.assertEqual((d['exit_code'],len(run)),(0,1))
        c=run[0][0];self.assertEqual(classify(JOB,c,fake_term(c,0),None,None),'INCOMPLETE_ZERO_EXIT')
        self.assertEqual(classify(JOB,c,fake_term(c,0,completion_artifact_verified=False),None,fake_evidence(c,True)),'INCOMPLETE_ZERO_EXIT')

    def test_true_oom_safe_retry_and_no_budget_reset(self):
        self.make();d,issued,h,locks=self.cases(sequence=[1,0]);self.assertEqual(d['outcome'],'COMPLETE')
        self.assertEqual([r.gpu_lock_ms for _,r,_ in issued],[80,60]);self.assertEqual(len(h),2)
        self.assertGreater(len(locks),len(h));self.assertTrue((self.p/'attempt-0.result.json').exists())
        same,none,_,_=self.cases(sequence=[0]);self.assertEqual((same,none),(d,[]))

    def test_two_ooms_stop_and_raw_code_preserved(self):
        self.make();d,issued,_,_=self.cases(sequence=[1,76]); self.assertEqual((d['outcome'],d['raw_exit_code'],len(issued)),('CUDA_OOM',76,2))

    def test_owner_authorization_is_required(self):
        self.make();d,issued,_,_=self.cases(sequence=[1],approved=False);self.assertEqual((d['outcome'],len(issued)),('CUDA_OOM',1))

    def test_no_claim_replay_on_persistent_restart(self):
        (self.p/'attempt-0.claim.json').write_text('{}');d,issued,_,_=self.cases(sequence=[0]);self.assertEqual((d['outcome'],len(issued)),('RECONCILE_REQUIRED',0))

    def test_missing_checkpoint_no_fresh_restart(self):
        d,issued,_,_=self.cases(sequence=[1]);self.assertEqual((d['outcome'],d['raw_exit_code'],len(issued)),('ENGINEERING_STOP',1,1))

    def test_guard_and_cgroup_prevent_retry(self):
        self.make();d,issued,_,_=self.cases(sequence=[1],modified={0:{'owned_remaining_pids':1}})
        self.assertEqual((d['outcome'],len(issued)),('CLEANUP_UNVERIFIED',1))

    def test_ram_cuda_guard_fails_after_failure(self):
        self.make();d,issued,h,_=self.cases(sequence=[1],ready=[True,False]);self.assertEqual((d['outcome'],len(issued),len(h)),('ENGINEERING_STOP',1,2))

    def test_budget_deficit_from_original_receipt(self):
        self.make();d,issued,_,_=self.cases(sequence=[1],left=Meter(50,40,40));self.assertEqual((d['outcome'],len(issued)),('ENGINEERING_STOP',1))

    def test_unknown_budget_proof_no_retry(self):
        self.make();d,issued,_,_=self.cases(sequence=[1],meter=False);self.assertEqual((d['outcome'],len(issued)),('ENGINEERING_STOP',1))

    def test_owner_stop_before_claim(self):
        d,issued,_,_=self.cases(sequence=[1],owner_stop=True);self.assertEqual((d['exit_code'],len(issued)),(75,0))

    def test_latest_atomic_orphan_corruption_identity(self):
        self.make(7);a=self.make(9);(self.cp/'update-000000000010.ckpt').write_text('partial orphan')
        d=latest(self.cp,JOB,10,json.load);self.assertEqual(d['seal'],a.name)
        with self.assertRaises(Blocked): latest(self.cp,JOB,8,json.load)
        q=self.cp/'update-000000000009.ckpt'
        q.write_text(json.dumps(ck(9))+' ');self.assertTrue((self.cp/'update-000000000007.ckpt').is_file())
        with self.assertRaisesRegex(Blocked,'checksum'): latest(self.cp,JOB,10,json.load)
        q.write_text('{"partial"');
        with self.assertRaises(ValueError): latest(self.cp,JOB,10,json.load)

    def test_seal_publication_failure_does_not_move_old(self):
        old=self.make(7)
        with patch('recovery.publish',side_effect=OSError('lost seal write')):
            with self.assertRaises(OSError): self.make(9)
        self.assertEqual(latest(self.cp,JOB,10,json.load)['seal'],old.name)

    def test_failed_marker_directory_fsync_keeps_only_old_checkpoint(self):
        old=self.make(7)
        with patch('recovery.fsync_parent',side_effect=[None,OSError('dir fsync injected')]):
            with self.assertRaises(OSError): self.make(9)
        self.assertEqual(latest(self.cp,JOB,10,json.load)['seal'],old.name)

    def test_different_recipe_missing_rng_and_lr_reset_rejected(self):
        w=ck(9);w['identity']['recipe_sha256']='e'*64
        with self.assertRaises(Blocked): self.make(w=w)
        w=ck(9);w['state_sha256'].pop('rng')
        with self.assertRaises(Blocked): self.make(w=w)
        self.make(); d=latest(self.cp,JOB,10,json.load)
        for field in ('lrs','next_lrs'):
            w=ck(9);w[field]=[1e-4,1e-4]
            with self.assertRaisesRegex(Blocked,'Restored'):verify_restored(d,w,JOB)
        w=ck(9);w['state_sha256']['optimizer']='e'*64
        with self.assertRaisesRegex(Blocked,'Restored'):verify_restored(d,w,JOB)

    def test_result_evidence_precedence_and_binding(self):
        c={'unit':'mmd-a.service','nonce':'nonce','attempt':0};f=fake_evidence(c)
        self.assertEqual(classify(JOB,c,fake_term(c),f,None),'CUDA_OOM')
        cases=[(fake_term(c,76),None,'UNKNOWN_NONZERO'),(fake_term(c),f|{'nonce':'else'},'UNKNOWN_NONZERO'),
              (fake_term(c,-9,result='oom-kill',signal=9),f,'HOST_OOM'),
              (fake_term(c,-9,result='signal',signal=9),f,'KILLED_OR_AMBIGUOUS'),
              (fake_term(c,-11,result='core-dump',signal=11),f,'NATIVE_CRASH'),
              (fake_term(c,-15,result='timeout',signal=15),f,'TIMEOUT'),
              (fake_term(c,1,driver_fault=True),f,'GPU_FATAL'),
              (fake_term(c),f|{'detail':'CUDA out of memory. device-side assert'},'GPU_FATAL'),
              (fake_term(c),f|{'detail':'DefaultCPUAllocator: out of memory'},'HOST_MEMORY_ERROR'),
              (fake_term(c),f|{'kind':'PYTHON_ERROR','exception':'RuntimeError'},'PYTHON_ERROR')]
        for T,F,K in cases:
            self.assertEqual(classify(JOB,c,T,F,None),K)
        with self.assertRaises(Blocked): classify(JOB,c,fake_term(c,invocation_matched=False),f,None)

    def test_exception_witness_and_fatal_text(self):
        c={'nonce':'nonce','attempt':0};file=self.p/'error.json'
        record_exception(file,OutOfMemoryError('CUDA out of memory'),JOB,c,INV,10,OutOfMemoryError)
        self.assertEqual(json.loads(file.read_text())['kind'],'TYPED_CUDA_OOM')
        f=self.p/'fatal.json';record_exception(f,OutOfMemoryError('CUDA out of memory\nillegal memory access'),JOB,c,INV,10,OutOfMemoryError)
        self.assertEqual(json.loads(f.read_text())['kind'],'GPU_FATAL')
        g=self.p/'accelerator.json';record_exception(g,AcceleratorError('CUDA error: out of memory'),JOB,c,INV,10,OutOfMemoryError,AcceleratorError)
        proof=json.loads(g.read_text());self.assertEqual(proof['kind'],'TYPED_CUDA_OOM')
        self.assertEqual(classify(JOB,c|{'unit':'mmd-a.service'},fake_term(c|{'unit':'mmd-a.service'}),proof,None),'CUDA_OOM')

    def test_real_file_lock_conflict_and_inode_binding(self):
        p=self.p/'gpu.lock';p.touch(); q=self.p/'other';q.touch()
        with p.open('a') as owner, p.open('a') as challenger:
            fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB); inherited_lock(owner.fileno(),p)
            with self.assertRaises(Blocked): inherited_lock(challenger.fileno(),p)
            with self.assertRaises(Blocked): inherited_lock(owner.fileno(),q)

    def test_systemd_real_status_contract_mocked(self):
        u='mmd-fixture.service';cg=self.p/'app.slice'/u;cg.mkdir(parents=True)
        (cg/'memory.events').write_text('oom_kill 0\n');(cg/'cgroup.events').write_text('populated 0\n')
        q=dict(Id=u,InvocationID=INV,ControlGroup='/app.slice/'+u,KillMode='control-group',OOMPolicy='kill',ActiveState='active')
        e=enroll({'unit':u},q,self.p)
        t=q|dict(ActiveState='failed',SubState='failed',MainPID='0',ControlPID='0',ExecMainCode='1',ExecMainStatus='76',Result='exit-code')
        args=dict(launcher_rc=1,accounting_complete=True)
        z=terminal(e,t,**args);self.assertEqual((z['raw_exit_code'],z['systemd_run_wait_rc']),(76,1));self.assertTrue(z['cgroup_empty_verified'])
        (cg/'memory.events').write_text('oom_kill 1\n');(cg/'cgroup.events').write_text('populated 1\n')
        z=terminal(e,t,**args);self.assertFalse(z['cgroup_empty_verified']);self.assertTrue(z['cgroup_oom_kill'])
        with self.assertRaises(Blocked): terminal(e,t|{'InvocationID':'','MainPID':'123'},**args)

    def test_guard_linux_queries_mocked_nvidia_and_host(self):
        (self.p/'pressure').mkdir()
        (self.p/'meminfo').write_text('MemAvailable: 8880000 kB\n')
        for name in ('io','memory'):(self.p/'pressure'/name).write_text('full avg10=0.00 avg60=0.00 avg300=0.00 total=0\n')
        def calls(a,timeout=8):return 'GPU-x, 12\n' if '--query-gpu=uuid,memory.used' in a else ''
        x=dict(proc=self.p,call=calls,sleep=lambda _:None,lock=lambda:None,stop_requested=lambda:False)
        p=Headroom('GPU-x',16,8000000,.2,1)
        self.assertTrue(bounded_health(p,lambda:None,**x)['ready'])
        (self.p/'meminfo').write_text('MemAvailable: 888 kB\n'); self.assertFalse(bounded_health(p,lambda:None,**x)['ready'])
        (self.p/'meminfo').write_text('MemAvailable: 8880000 kB\n');
        def gpu_busy(a,timeout=8):return 'GPU-x, 12\n' if '--query-gpu=uuid,memory.used' in a else 'GPU-x, 44561\n'
        self.assertFalse(bounded_health(p,lambda:None,**(x|{'call':gpu_busy}))['ready'])
        with self.assertRaises(Blocked):bounded_health(p,lambda:None,**(x|{'call':lambda a:'N/A\n'}))

if __name__=='__main__': unittest.main(verbosity=2)
