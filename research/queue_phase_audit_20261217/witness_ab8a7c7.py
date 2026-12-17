"""Offline negative witnesses for ab8a7c7 ONLY. OK asserts the old bug, not readiness."""
import json, os, runpy, subprocess, sys, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import owl_pilot as p
from phase_contract import Journal, atomic, projection
from test_gate import fixture, contract
import transport_gate as gate

class NegativeWitnesses(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=r=Path(tmp.name)
        self.j=j=Journal(r,'fake','f'*64,p.CAPS,{'raw'},{'score'})
        self.cost={'cpu_ns':100,'wall_ns':100,'disk_bytes':20,'gpu_ns':100}
        (r/'raw').write_text('synthetic')
        j.claim('gpu','model','a'*32)
        j.gpu_ready('model','a'*32,{'raw':'raw'},self.cost,True)
        for obj in (patch.multiple(p,JOB=r,J=j),patch.object(p,'real_cgroup',return_value=(r,'b'*32)),
                    patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':''})):
            obj.start()
            self.addCleanup(obj.stop)

    def test_resource_wait_exception_strands_handoff(self):
        with patch.object(p,'unit',return_value={'ActiveState':'active'}), \
             patch.object(p.sp,'run',side_effect=subprocess.TimeoutExpired(['mock-reserve'],7)):
            with self.assertRaises(subprocess.TimeoutExpired):
                p.detached()
        self.assertEqual('CPU_PENDING',projection('done',self.j.read()))
        self.assertFalse((self.root/'complete.json').exists())

    def test_wall_expires_during_wait(self):
        with patch.object(self.j,'time_left',side_effect=ValueError('shared absolute wall cap')):
            with self.assertRaisesRegex(ValueError,'wall cap'):
                p.detached()
        self.assertEqual('CPU_PENDING',projection('done',self.j.read()))

    def test_terminal_published_without_complete(self):
        j=self.j
        j.claim('cpu','tail','b'*32)
        (self.root/'score').write_text('synthetic score')
        j.terminal('cpu','tail','b'*32,'COMPLETE',{'score':'score'},dict(self.cost,gpu_ns=0),True,'CPU done')
        # Equivalent durable files to a SIGKILL before complete(s).
        p.detached()
        self.assertEqual('COMPLETE',projection('done',j.read()))
        self.assertFalse((self.root/'complete.json').exists())

    def test_tail_died_after_claim_without_owner(self):
        self.j.claim('cpu','tail','b'*32)
        self.assertEqual('CPU_RUNNING',projection('done',self.j.read()))
        self.assertFalse((self.root/'complete.json').exists())

    def test_lost_resources_projected_exact(self):
        self.j.claim('cpu','tail','b'*32)
        state=self.j.fail_detached('OOM simulation',True)
        p.complete(state,'OOM simulation')
        final=json.loads((self.root/'complete.json').read_text())
        self.assertTrue(final['unmeasured_interrupted_resources'])
        self.assertIsInstance(final['cpu_core_s'],float)
        self.assertIsInstance(final['wall_s'],float)

    def test_old_complete_transport_skips_missing_files(self):
        # Model the real controller's early return on cached dispatch.result == COMPLETE.
        with patch.object(sys,'argv',['transport_gate.py','--wrapper']), \
             patch.object(subprocess,'run',return_value=subprocess.CompletedProcess([],0)), \
             patch.object(Path,'read_text',side_effect=AssertionError('NO RECEIPTS AVAILABLE')):
            with self.assertRaises(SystemExit) as result:
                runpy.run_path(gate.__file__,run_name='__main__')
        self.assertEqual(result.exception.code,0)

    def test_partial_sidecar_identity_and_cost_gap(self):
        data=fixture()
        data[1]['cpu_primary_rescue_sha256']='unverified'
        data[1]['cpu_sidecar_receipt_sha256']='unverified'
        data[1]['cumulative']['gpu_lock_seconds']+=500.
        self.assertEqual(contract(*data),'PARTIAL')

    def test_partial_phase_inconsistent_exit(self):
        data=fixture()
        data[1]['phases']['export-dcr'].update(exit=-9,error=None)
        self.assertEqual(contract(*data),'PARTIAL')

    def test_partial_unnamed_consumer(self):
        from install_gate import mutate, ORIGINAL, ID
        q={'paused':False,'tasks':[{'spec':{'id':ID,'stages':[{'name':'recover_existing_a700_endpoints',
            'argv':ORIGINAL,'resume_argv':ORIGINAL}]},'stage':0,'status':'queued'},
            {'spec':{'id':'astra-k-transfer-20261217a','stages':[{'argv':['wrong-consumer']}]}}]}
        self.assertEqual(mutate(q,'check')['next'],'astra-k-transfer-20261217a')

if __name__=='__main__':unittest.main(verbosity=2)
