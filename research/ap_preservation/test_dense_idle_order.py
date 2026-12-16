"""Scratch-only tests, no GPU imports/snapshots or real shared lock."""
import ast
import fcntl
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any
import unittest

from dense_idle_order import OrderedGPU, prove_lock, prove_self, verify_snapshot

PIN='8d179397b9e6a645fd1eea4598e8693903632e2f6401be913ed9cc23a9543337'
if __name__=='__main__':
    SOURCE=Path(sys.argv.pop(1)).read_bytes()
    assert hashlib.sha256(SOURCE).hexdigest()==PIN
    node=next(n for n in ast.parse(SOURCE).body
              if isinstance(n,ast.FunctionDef) and n.name=='require_gpu_idle_snapshot')
    env={'Any':Any}
    exec(compile(ast.Module(body=[node],type_ignores=[]),'pinned native idle guard','exec'),env)
    guard=env['require_gpu_idle_snapshot']
else:
    guard=None


class TestAdmission(unittest.TestCase):
    def setUp(self):
        self.t=tempfile.TemporaryDirectory()
        self.addCleanup(self.t.cleanup)
        self.tmp=Path(self.t.name)
        self.unit='mmd-ecdet-dense-a700-20261216a-idleorder.service'
        self.cg='/user.slice/user-1000.slice/user@1000.service/app.slice/'+self.unit
        self.state=dict(ActiveState='active',InvocationID='frozen-invocation',
                        MainPID='500',ControlGroup=self.cg)
        self.pid=os.getpid()
        self.exe=Path(sys.executable)
        self.proc(500,100,self.cg)
        self.proc(self.pid,500,self.cg)

    def proc(self,pid,ppid,cgroup):
        p=self.tmp/str(pid);p.mkdir(exist_ok=True)
        (p/'stat').write_text(f'{pid} (python program) S {ppid} '+'0 '*17+'9000 0 0\n')
        (p/'cgroup').write_text(f'0::{cgroup}\n')
        if not (p/'exe').exists():
            (p/'exe').symlink_to(self.exe)

    def own(self,name,inv='frozen-invocation'):
        return prove_self(self.unit,name,proc=self.tmp,get_unit=lambda _: self.state,
                          pid=self.pid,invocation=inv)

    def snap(self,apps='',used=104):
        return dict(gpus=[dict(name='NVIDIA GeForce RTX 5050 Laptop GPU',
                               memory_used_mib=used,utilization_percent=0,memory_total_mib=8151)],
                    compute_processes=apps)

    def test_own_low_context(self):
        a=verify_snapshot(self.snap(f'{self.pid}, {self.exe}, 84 MiB'),guard,self.own)
        self.assertEqual((a[0]['pid'],a[0]['memory_mib'],a[0]['main_pid']),(self.pid,84,500))

    def test_self_not_blanket_cgroup_trust(self):
        self.proc(self.pid,500,'/different.scope')
        with self.assertRaisesRegex(RuntimeError,'escaped'):
            verify_snapshot(self.snap(f'{self.pid}, {self.exe}, 84 MiB'),guard,self.own)

    def test_self_outside_authorized_process_tree(self):
        self.proc(self.pid,1,self.cg)
        with self.assertRaisesRegex(RuntimeError,'ancestry'):
            verify_snapshot(self.snap(f'{self.pid}, {self.exe}, 84 MiB'),guard,self.own)

    def test_self_stale_invocation_or_unknown_pid(self):
        with self.assertRaisesRegex(RuntimeError,'invocation'):
            self.own(str(self.exe),'not-owner')
        (self.tmp/str(self.pid)/'stat').unlink()
        with self.assertRaises(OSError):
            self.own(str(self.exe))

    def test_unit_change_during_self_proof_rejected(self):
        snapshots=iter((self.state,{**self.state,'MainPID':'501'}))
        with self.assertRaisesRegex(RuntimeError,'changed'):
            prove_self(self.unit,str(self.exe),proc=self.tmp,get_unit=lambda _:next(snapshots),
                       pid=self.pid,invocation='frozen-invocation')

    def test_unrelated_executable_not_our_pid(self):
        other=self.tmp/'different_python'
        other.touch()
        with self.assertRaisesRegex(RuntimeError,'does not identify'):
            self.own(str(other))

    def test_self_above_original_total_memory_threshold(self):
        with self.assertRaisesRegex(RuntimeError,'GPU is not idle'):
            verify_snapshot(self.snap(f'{self.pid}, {self.exe}, 500 MiB',540),guard,self.own)

    def test_external_same_uid_diff_cgroup_and_mixed_rows(self):
        child=subprocess.Popen([sys.executable,'-c','import time;time.sleep(10)'])
        self.proc(child.pid,self.pid,'/external.same_uid.scope')
        try:
            for apps in (f'{child.pid}, {self.exe}, 25 MiB',
                         f'{child.pid}, {self.exe}, 25 MiB\n{self.pid}, {self.exe}, 84 MiB'):
                with self.assertRaisesRegex(RuntimeError,'GPU is not idle'):
                    verify_snapshot(self.snap(apps),guard,self.own)
        finally:
            child.terminate()
            child.wait(timeout=3)

    def test_controlled_data_loader_is_not_authorized_cuda_child(self):
        child=subprocess.Popen([sys.executable,'-c','import time;time.sleep(10)'])
        try:
            self.proc(child.pid,self.pid,self.cg)
            with self.assertRaisesRegex(RuntimeError,'GPU is not idle'):
                verify_snapshot(self.snap(f'{child.pid}, {self.exe}, 84 MiB'),guard,self.own)
        finally:
            child.terminate();child.wait(timeout=3)

    def test_unknown_telemetry_fails(self):
        for a in ('[Not Supported]', f'{self.pid}, {self.exe}, N/A',
                  f'{self.pid}, {self.exe}, 5 MiB\n{self.pid}, {self.exe}, 6 MiB'):
            with self.assertRaises(RuntimeError):
                verify_snapshot(self.snap(a),guard,self.own)
        with self.assertRaises(KeyError):
            verify_snapshot({},guard,self.own)

    def test_original_lock_conflict_does_not_snapshot_or_touch_cuda(self):
        p=self.tmp/'scratch-not-production.lock'
        one=os.open(p,os.O_CREAT|os.O_RDWR,0o600)
        fcntl.flock(one,fcntl.LOCK_EX|fcntl.LOCK_NB)
        events=[]
        def take():
            two=os.open(p,os.O_RDWR)
            try: fcntl.flock(two,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except OSError:
                os.close(two);raise
            return two,p
        g=self.gate(take,events)
        try:
            with self.assertRaises(OSError): g.acquire()
            with self.assertRaisesRegex(RuntimeError,'held'): g.snapshot()
            self.assertEqual(events,[])
        finally:
            os.close(one)

    def gate(self,take,events):
        return OrderedGPU(native_lock=take,
            native_snapshot=lambda **k:events.append('native_snapshot_no_cuda') or self.snap(),
            native_guard=lambda r,a:(guard(r,a),events.append('native_guard_success')),
            prove_owner=self.own,prove_fd=lambda *a:events.append('observed_lock'),
            mark_acquired=lambda:events.append('deadline_starts'),
            cuda_limit=lambda:events.append('cuda_cap_after_guard') or {},
            emit=lambda a:events.append('receipt'))

    def test_success_order_without_extra_context(self):
        e=[]
        p=self.tmp/'scratch-order.lock'
        fd=os.open(p,os.O_CREAT|os.O_RDWR,0o600)
        def take(): e.append('native_lock'); return fd,p
        g=self.gate(take,e)
        try:
            g.acquire();g.snapshot()
            self.assertEqual(e, ['native_lock','deadline_starts','observed_lock','observed_lock',
                                 'native_snapshot_no_cuda','native_guard_success','observed_lock',
                                 'cuda_cap_after_guard','receipt'])
        finally:os.close(fd)

    @unittest.skipUnless(sys.platform.startswith('linux'),'actual Linux fdinfo only')
    def test_linux_fd_attestation_scratch(self):
        p=self.tmp/'physical-scratch.lock'
        d=os.open(p,os.O_CREAT|os.O_RDWR,0o600)
        try:
            fcntl.flock(d,fcntl.LOCK_EX|fcntl.LOCK_NB)
            prove_lock(d,p,p)
            fcntl.flock(d,fcntl.LOCK_UN)
            with self.assertRaisesRegex(RuntimeError,'FD'):
                prove_lock(d,p,p)
        finally:os.close(d)


if __name__=='__main__':
    unittest.main()
