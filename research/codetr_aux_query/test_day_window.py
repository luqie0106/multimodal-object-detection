"""CPU-only clock and actual runtime parent routing; no labels, assets or GPU."""
import contextlib
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import day_window as W
import runtime as R


class SignedClock(unittest.TestCase):
    def test_admits_whole_original_budget(self):
        self.assertEqual(W.admit(W.OPEN),W.OPEN)
        self.assertEqual(W.admit(W.CLOSE-505),W.CLOSE-505)
    def test_before_open_late_queued_and_next_day_rejected(self):
        for w in (W.OPEN-1,W.CLOSE-504,W.CLOSE,W.CLOSE+10, W.CLOSE+86400):
            with self.subTest(w=w),self.assertRaises(TimeoutError):W.admit(w)
    def test_suspend_resume_wall_wins_while_monotonic_barely_moved(self):
        c=W.Deadline(1700,W.CLOSE-25)
        self.assertEqual(c.remaining(monotonic=1301,wall=W.CLOSE-24),-1)
        self.assertEqual(c.remaining(monotonic=1301,wall=W.CLOSE-20),-5)
    def test_relative_cutoff_wins_before_hard_ceiling(self):
        self.assertEqual(W.wall_cutoff(W.OPEN+30),W.OPEN+502)
        self.assertEqual(W.wall_cutoff(W.CLOSE-45),W.CLOSE-25)
        c=W.Deadline(1700,W.OPEN+505)
        self.assertEqual(c.remaining(monotonic=1690,wall=W.OPEN+300),10)
        self.assertEqual(c.remaining(monotonic=1301,wall=W.OPEN+501),4)
    def test_actual_outer_gpu_route_refuses_stale_lease_without_child(self):
        tag='f'*64
        ready={'source':'test','files':{}}
        apps=lambda:[]
        def read(p):return {'outcome':'INDEPENDENT_PASS_B_AUX_QUERY_PRECHECK','source':'test',
                            'ready_sha256':tag,'fifo_spec_sha256':'fake'}
        for w in (W.OPEN-1,W.CLOSE-504,W.CLOSE+1):
            with self.subTest(w=w),tempfile.TemporaryDirectory() as d,contextlib.ExitStack() as st:
                d=Path(d)
                lock=d/'existing-native.lock';lock.touch()
                fd=st.enter_context(lock.open('r+b'))
                for k,v in dict(LOCK=lock,OUT=d,apps=apps,ready=lambda _:ready,rd=read,digest=lambda _:'fake',
                       queue_task=lambda:{'started':w,'spec':R.spec(tag)},
                       props=lambda _:{'ActiveState':'inactive','MainPID':'0','ControlPID':'0'}).items():
                    st.enter_context(patch.object(R,k,v))
                st.enter_context(patch.dict(os.environ,{'MMD_GPU_LOCK_FD':str(fd.fileno())}))
                st.enter_context(patch('time.time',return_value=w))
                host=st.enter_context(patch.object(R,'frozen_host',side_effect=AssertionError('late branch accessed host')))
                child=st.enter_context(patch.object(R.sp,'Popen',side_effect=AssertionError('late branch spawned child')))
                self.assertEqual(R.gpu(tag),1)
                self.assertFalse(host.called);self.assertFalse(child.called)
                self.assertFalse((d/'gpu').exists())
                import json
                z=json.loads((d/'gpu-terminal.json').read_bytes())
                self.assertTrue(z['safe_release'])
                self.assertFalse(z['gpu_child_spawned'])
                self.assertIsNone(z['gpu_bank_sha256'])

    def test_actual_parent_stops_owned_child_after_wall_jump_preserves_frames(self):
        import json
        from types import SimpleNamespace
        tag='f'*64
        pst=W.OPEN+3600
        wall=[pst]
        stopped=[]
        with tempfile.TemporaryDirectory() as dt,contextlib.ExitStack() as st:
            d=Path(dt);lock=d/'existing-native.lock';lock.touch()
            fd=st.enter_context(lock.open('r+b'))
            def read(p):return {'outcome':'INDEPENDENT_PASS_B_AUX_QUERY_PRECHECK','source':'test',
                                'ready_sha256':tag,'fifo_spec_sha256':'fake'}
            def props(_):
                if not stopped:return {'ActiveState':'active','MainPID':'5','ControlPID':'0'}
                return {'ActiveState':'inactive','MainPID':'0','ControlPID':'0'}
            def stop(args,**kw):
                self.assertEqual(args,['systemctl','--user','stop',R.GPUUNIT])
                stopped.append(True)
                return SimpleNamespace(returncode=0)
            class Child:
                def wait(self,timeout):
                    if stopped:return 143
                    (d/'gpu'/'frame-already-sealed.npz').write_bytes(b'fixture')
                    wall[0]=W.CLOSE+1
                    raise R.sp.TimeoutExpired('fixture',timeout)
            for k,v in dict(LOCK=lock,OUT=d,apps=lambda:[],ready=lambda _:{'source':'test','files':{}},
                rd=read,digest=lambda _:'fake',queue_task=lambda:{'started':pst,'spec':R.spec(tag),'run_token':'unique'},
                props=props,frozen_host=lambda:SimpleNamespace(one_recovery_lease=contextlib.nullcontext,
                        await_low_pressure=lambda check,**kw:check())).items():
                st.enter_context(patch.object(R,k,v))
            st.enter_context(patch.dict(os.environ,{'MMD_GPU_LOCK_FD':str(fd.fileno())}))
            st.enter_context(patch('time.time',side_effect=lambda:wall[0]))
            launch=st.enter_context(patch.object(R.sp,'Popen',return_value=Child()))
            st.enter_context(patch.object(R.sp,'run',side_effect=stop))
            self.assertEqual(R.gpu(tag),1)
            self.assertEqual(launch.call_count,1)
            self.assertEqual(stopped,[True])
            self.assertEqual((d/'gpu'/'frame-already-sealed.npz').read_bytes(),b'fixture')
            seal=json.loads((d/'gpu-terminal.json').read_bytes())
            self.assertTrue(seal['gpu_child_spawned'])
            self.assertTrue(seal['safe_release'])
            self.assertIsNone(seal['gpu_bank_sha256'])
            self.assertEqual(seal['outcome'],'ENGINEERING_OR_RESOURCE_STOP')

if __name__=='__main__':unittest.main()
