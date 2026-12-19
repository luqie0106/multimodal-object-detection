"""Local bounded dispatcher contract test; no real service/queue/GPU or model."""
import json, tempfile, unittest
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

    def test_no_GPU_path_from_ready_none(self):
        with self.assertRaises((FileNotFoundError,RuntimeError)):
            N.ready('a'*64)

if __name__=='__main__':unittest.main(verbosity=2)
