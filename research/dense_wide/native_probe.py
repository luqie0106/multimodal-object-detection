"""Local bounded dispatcher contract test; no real service/queue/GPU or model."""
import json, os, tempfile, unittest
from unittest import mock
from pathlib import Path
import native as N

class NativeCold(unittest.TestCase):
    def test_exact_only_after_admin_hold_and_authorization(self):
        s=N.spec('a'*64)
        self.assertEqual(s['after'],[N.B_HOLD])
        self.assertNotIn('requires_artifacts',s)
        self.assertEqual(s['authorization'],N.USER_APPROVAL)
        self.assertEqual(len(s['stages']),1)
        self.assertNotIn('resume_argv',s['stages'][0])
        self.assertTrue(N.enough_wall(N.ABS_STOP-N.GPU_S-N.DRAIN))
        self.assertFalse(N.enough_wall(N.ABS_STOP-N.GPU_S-N.DRAIN+1))

    def test_clean_B_failure_never_requires_fitness_asset(self):
        with tempfile.TemporaryDirectory() as t:
            f=Path(t)/'hold.json'
            b={'id':N.B,'formal_terminal':{'kind':'missing','path':'unwritten'},'outcome':'ENGINEERING_FAILURE'}
            r={'outcome':'COMPLETE','reason':'SCOPED_OWNER_BARRIER_ONLY','preceding':N.B,
               'preceding_formal_terminal':b['formal_terminal'],'preceding_task_outcome':b['outcome']}
            f.write_text(json.dumps(r))
            h={'id':N.B_HOLD,'formal_terminal':{'sha256':N.sha(f)},'outcome':'COMPLETED'}
            q=dict(pause_policy={'system':None},tasks=[{'spec':{'id':N.B}},{'spec':{'id':N.B_HOLD,'terminal_receipt':str(f)}}])
            # The already deployed original comparator owns real proof validation.
            source=mock.Mock()
            def terminal(_n,row,hold=False):return h if hold else b
            source.terminal.side_effect=terminal
            with mock.patch.object(N,'native_comparator',return_value=(source,None)):
                self.assertEqual(N.actual_b(q),dict(b=b,hold=h))
                with self.assertRaises(RuntimeError):N.actual_b({**q,'pause_policy':{'system':'system-fault'}})
                with mock.patch.object(N,'bind',return_value={**r,'preceding_task_outcome':'COMPLETED'}):
                    with self.assertRaises(RuntimeError):N.actual_b(q)

    def test_only_native_dispatcher_can_bridge_own_Popen_claim_gap(self):
        tag='a'*64; token='b'*32
        def snap(pid=None,pgid=None,fence_token=token):
            return dict(tasks=[dict(spec=N.spec(tag),status='running',run_token=token,pid=pid)],
                        release_fence=dict(id=N.TASK,gpu=True,token=fence_token,pgid=pgid))
        e={'MMD_QUEUE_RUN_TOKEN':token,'MMD_GPU_LOCK_FD':'9'}
        with mock.patch.dict(os.environ,e),mock.patch.object(N.time,'sleep') as sl,             mock.patch.object(Path,'stat'),mock.patch.object(N.os.path,'samestat',return_value=True):
            with mock.patch.object(N,'read',side_effect=[snap(),snap(812,812)]):
                self.assertEqual(N.genuine_row(tag,dispatcher_pid=812)['pid'],812)
                sl.assert_called_once()
            sl.reset_mock()
            for bad,dispatcher in ((snap(),None),(snap(812,None),812),(snap(813,813),812),(snap(fence_token='wrong'),812)):
                with mock.patch.object(N,'read',return_value=bad),self.assertRaises(RuntimeError):
                    N.genuine_row(tag,dispatcher_pid=dispatcher)
            sl.assert_not_called()
            with mock.patch.object(N,'read',return_value=snap()),                 mock.patch.object(N.time,'monotonic',side_effect=[0.,1.5]),self.assertRaises(RuntimeError):
                N.genuine_row(tag,dispatcher_pid=812)

    def test_never_started_export_is_physically_drained_not_complete(self):
        self.assertTrue(N.drained(dict(LoadState='not-found',ActiveState='inactive',MainPID='0',
                                       ControlPID='0',ControlGroup='',Result='success')))
        self.assertFalse(N.drained(dict(LoadState='loaded',ActiveState='active',MainPID='100',
                                        ControlPID='0',ControlGroup='')))

    def test_no_GPU_path_from_ready_none(self):
        with self.assertRaises((FileNotFoundError,RuntimeError)):
            N.ready('a'*64)

if __name__=='__main__':unittest.main(verbosity=2)
