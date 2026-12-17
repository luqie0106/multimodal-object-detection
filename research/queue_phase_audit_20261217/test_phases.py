from __future__ import annotations
import fcntl,json,os,subprocess as sp,sys,tempfile,time,unittest
from pathlib import Path
from phase_contract import Journal,atomic,dependency,projection
HERE=Path(__file__).resolve().parent
CAP={'cpu_ns':10**10,'gpu_ns':10**10,'wall_ns':10**11,'disk_bytes':1<<20}
COST={'cpu_ns':1000,'gpu_ns':1000,'wall_ns':1000,'disk_bytes':100}
PLAN='f'*64
def fresh(path,job='one'):return Journal(path,job,PLAN,CAP,{'native'},{'report'})
def publish(j,p):
    (p/'native').write_text('complete native candidate asset')
    assert j.claim('gpu','test.gpu','0'*32)
    j.gpu_ready('test.gpu','0'*32,{'native':'native'},COST,True)

class Stages(unittest.TestCase):
    def test_live_legacy_worker_advances_across_outstanding_cpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            t=Path(tmp); (t/'study').mkdir(); (t/'independent').mkdir()
            # Unlike live trials these stage workers have no access to any CUDA,
            # real project files or the real lock.
            stage=HERE/'test_phase_fixture.py'
            def spec(i,mode):
                return dict(id=i,authorized=True,cwd=str(t),directory=str(t/i),gpu=False,
                 env=dict(CUDA_VISIBLE_DEVICES=''),stages=[dict(name='gpu_handoff',argv=[sys.executable,'-B',str(stage),mode,str(t)])])
            tasks=[{'status':'queued','stage':0,'spec':spec('study','gpu_attach')},
                   {'status':'queued','stage':0,'spec':spec('independent','next_gpu')}]
            atomic(t/'state.json',{'paused':False,'tasks':tasks})
            with (t/'worker.log').open('w') as f:
                p=sp.Popen([sys.executable,'-B',str(HERE/'worker_before.py'),'--root',str(t),'worker'],
                    stdout=f,stderr=sp.STDOUT,env={**os.environ,'CUDA_VISIBLE_DEVICES':''},start_new_session=True)
            try:
                end=time.monotonic()+15
                while not (t/'next.receipt').exists() and time.monotonic()<end:time.sleep(.04)
                j=fresh(t/'study'); state=j.read()
                self.assertEqual(state['status'],'CPU_RUNNING')
                self.assertFalse((t/'study'/'formal.complete').exists())
                self.assertEqual(projection('done',state),'CPU_RUNNING')
                with (t/'study'/'score.release').open('x') as f:f.write('ok\n')
                while not (t/'study'/'formal.complete').exists() and time.monotonic()<end:time.sleep(.03)
                done=json.loads((t/'study'/'formal.complete').read_text())
                next_data=json.loads((t/'next.receipt').read_text())
                self.assertEqual(done['status'],'COMPLETE')
                self.assertLess(next_data['acquired_ns'],done['completed_ns'])
                self.assertGreater(next_data['acquired_ns'],state['events'][1]['at_ns'])
                q=json.loads((t/'state.json').read_text())
                self.assertFalse(q['paused']);self.assertEqual(q['tasks'][0]['status'],'done')
                print(f"SYNTHETIC_TIMELINE released_to_next_ms={(next_data['acquired_ns']-state['events'][1]['at_ns'])/1e6:.1f} "
                      f"next_gpu_before_formal_cpu_complete_ms={(done['completed_ns']-next_data['acquired_ns'])/1e6:.1f}")
            finally:
                # Release test latch on failure: never leak the fixture detached process.
                (t/'study'/'score.release').touch(exist_ok=True)
                os.killpg(p.pid,15);p.wait(timeout=3)

    def test_gpu_mutual_exclusion_and_consume_only_declared(self):
        with tempfile.TemporaryDirectory() as tmp:
            t=Path(tmp);stage=HERE/'test_phase_fixture.py'; lock=t/'fake.gpu.lock';lock.touch()
            with lock.open('r+') as fd:
                fcntl.flock(fd,fcntl.LOCK_EX)
                run=sp.run([sys.executable,'-B',str(stage),'try_gpu',str(t)],check=False)
                self.assertEqual(run.returncode,75)
            run=sp.run([sys.executable,'-B',str(stage),'try_gpu',str(t)],check=False)
            self.assertEqual(run.returncode,0)
            j=fresh(t);publish(j,t)
            s=j.read(); self.assertFalse(dependency(t,s,'native',accepted_status={'COMPLETE'}))
            self.assertTrue(dependency(t,s,'native',accepted_status={'CPU_PENDING'}))
            j.claim('cpu','test.cpu','1'*32)
            (t/'report').write_text('partial diagnostics, no AP promotion')
            s=j.terminal('cpu','test.cpu','1'*32,'PARTIAL',{'report':'report'},{**COST,'gpu_ns':0},True,'valid partial')
            self.assertTrue(dependency(t,s,'native',accepted_status={'PARTIAL'}))
            self.assertFalse(dependency(t,s,'native',accepted_status={'COMPLETE'}))
            self.assertFalse(dependency(t,s,'missing',accepted_status={'PARTIAL'}))
            (t/'native').write_text('tampered')
            self.assertFalse(dependency(t,s,'native',accepted_status={'PARTIAL'}))

    def test_bad_exit_crash_resume_and_duplicate_protection(self):
        with tempfile.TemporaryDirectory() as tmp:
            t=Path(tmp);j=fresh(t)
            self.assertTrue(j.claim('gpu','test.gpu','a'*32))
            self.assertFalse(j.claim('gpu','test.gpu','a'*32))
            with self.assertRaises(ValueError): j.claim('gpu','test.gpu','b'*32)
            (t/'native').write_text('partial')
            with self.assertRaises(ValueError):
                j.gpu_ready('test.gpu','a'*32,{'native':'native'},COST,False)
            self.assertEqual(j.read()['status'],'GPU_RUNNING')
            new=fresh(t)
            self.assertFalse(new.claim('gpu','test.gpu','a'*32))
            s=new.fail_detached('producer died mid-file',True,kind='gpu')
            self.assertEqual(s['status'],'FAILED')
            self.assertFalse(dependency(t,s,'native',accepted_status={'COMPLETE','PARTIAL'}))
            self.assertEqual(projection('queued',None),'GPU_PENDING')
            self.assertEqual(projection('blocked',None),'DEPENDENCY_UNMET')

    def test_monotonic_resume_requires_same_boot(self):
        with tempfile.TemporaryDirectory() as tmp:
            t=Path(tmp);j=fresh(t);publish(j,t)
            s=j.read();s['boot_id']='an-earlier-system-boot';atomic(j.j,s)
            with self.assertRaises(ValueError):fresh(t).claim('cpu','test.cpu','1'*32)

    def test_sealed_breakpoint_resume_only_cpu_and_monotone_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            t=Path(tmp);j=fresh(t);publish(j,t)
            new=fresh(t)
            self.assertTrue(new.verified_inputs({'native'}))
            self.assertTrue(new.claim('cpu','test.cpu','1'*32))
            self.assertFalse(j.claim('cpu','test.cpu','1'*32))
            with self.assertRaises(ValueError): new.claim('cpu','test.cpu','2'*32)
            (t/'report').write_text('official report')
            for cost in (COST,{**COST,'gpu_ns':0,'disk_bytes':99},{**COST,'gpu_ns':0,'cpu_ns':CAP['cpu_ns']}):
                with self.assertRaises(ValueError):
                    new.terminal('cpu','test.cpu','1'*32,'COMPLETE',{'report':'report'},cost,True,'bad accounting')
            s=new.terminal('cpu','test.cpu','1'*32,'COMPLETE',{'report':'report'},
                           {**COST,'gpu_ns':0},True,'official')
            self.assertEqual(s['resources']['cpu_ns'],2000)
            self.assertEqual(s['resources']['gpu_ns'],1000)
            self.assertTrue(dependency(t,s,'report',accepted_status={'COMPLETE'}))

if __name__=='__main__':unittest.main()
