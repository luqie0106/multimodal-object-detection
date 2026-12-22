import copy
import tempfile
import unittest
from pathlib import Path
from admission import put,digest,checked_read
from rearm import verify_zero_defer

GROUP='dot-night-1222-n3-reppoints-b'
TOKEN='b1'*16
class Cases(unittest.TestCase):
    def test_defers(self):
        with tempfile.TemporaryDirectory() as temp:
            d=Path(temp)/'attempt-r00'; tr=d/'train';tr.mkdir(parents=True)
            bp=d/'first-update-boundary.json';tp=d/'terminal.json'
            b=dict(schema='N3_R5_FIRST_UPDATE_BOUNDARY_V1',task_id=GROUP,run_token=TOKEN,
                   prior_successful_updates=0,decision='DEFER',priority_pending=['official-prod'])
            put(bp,b);bs=digest(checked_read(bp))
            t=dict(outcome='ENGINEERING_STOP',reason='N3_ZERO_UPDATE_PRIORITY_DEFER',group_id=GROUP,task_id=GROUP,
                   run_token=TOKEN,actual_successful_updates=0,no_native_export=True,priority_decision_sha256=bs,native_task_id=GROUP,phase='b')
            put(tp,t);ts=digest(checked_read(tp))
            put(tr/'fit.result.json',dict(run_token=TOKEN,exit_code=76))
            row=dict(spec=dict(id=GROUP, directory=str(tr),terminal_receipt=str(tp),stages=[dict(name='fit')]),
                     status='failed',task_outcome='ENGINEERING_FAILURE',exit_code=76,stage=0,run_token=TOKEN,
                     release_proof=dict(safe=True,kernel_gpu_lock=dict(safe=True,kernel_reacquired_after_prior_handle_closed=True)),
                     formal_terminal=dict(kind='fresh',path=str(tp),sha256=ts))
            q=dict(paused=False)
            paths=[tr/'fit-rolling.json',d/'first-update-committed.json',d/'steps.jsonl']
            out=verify_zero_defer(q,row,GROUP,GROUP,'b')
            self.assertEqual(out['previous_native_terminal_sha256'],ts)
            for key,value in [('exit_code',1),('stage',1),('run_token','c4'*16),('status','running')]:
                changed=copy.deepcopy(row);changed[key]=value
                with self.assertRaises(ValueError):verify_zero_defer(q,changed,GROUP,GROUP,'b')
            for bad in (dict(paused=True),dict(release_fence={'id':'prod'})):
                with self.assertRaises(ValueError):verify_zero_defer(bad,row,GROUP,GROUP,'b')
            paths[0].touch()
            with self.assertRaises(ValueError):verify_zero_defer(q,row,GROUP,GROUP,'b')
            paths[0].unlink()
            put(bp,dict(b,decision='START'))
            with self.assertRaises(ValueError):verify_zero_defer(q,row,GROUP,GROUP,'b')
