import os,select,subprocess,sys,tempfile,time,unittest
from pathlib import Path
import e10_boundary_watch_v3 as W

class NativeLifetime(unittest.TestCase):
 def test_pid_start_identity_and_real_exit_wakes_before_timeout(self):
  with tempfile.TemporaryDirectory() as d:
   q=Path(d);src=q/'dispatch.py';src.write_text('import time\ntime.sleep(0.35)\n')
   p=subprocess.Popen([sys.executable,'-Bu',str(src),'run',W.RELEASE])
   f=W.event_fd([q]);owner=None
   try:
    a=W.proc_start(p.pid);boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    with self.assertRaises(AssertionError):W.dispatcher_handle(p.pid,a+1,boot,src)
    with self.assertRaises(AssertionError):W.dispatcher_handle(p.pid,a,'wrong-boot',src)
    with self.assertRaises(AssertionError):W.dispatcher_handle(p.pid,a,boot,q/'wrong.py')
    owner=W.dispatcher_handle(p.pid,a,boot,src);W.require_owner(owner)
    (q/'native-event').touch();W.wait_activity(f,owner,0.3);W.require_owner(owner)
    begin=time.monotonic()
    with self.assertRaisesRegex(ProcessLookupError,'ORIGINAL_DISPATCHER_EXITED'):W.wait_activity(f,owner,1.5)
    self.assertLess(time.monotonic()-begin,0.65)
    with self.assertRaises(ProcessLookupError):W.require_owner(owner)
   finally:
    p.wait(timeout=5)
    os.close(f)
    if owner is not None:os.close(owner)

 def test_simultaneous_file_and_exit_prioritizes_no_control(self):
  with tempfile.TemporaryDirectory() as d:
   q=Path(d);src=q/'dispatch.py';src.write_text('import time\ntime.sleep(0.1)\n')
   p=subprocess.Popen([sys.executable,'-Bu',str(src),'run',W.RELEASE])
   f=W.event_fd([q]);owner=None
   try:
    owner=W.dispatcher_handle(p.pid,W.proc_start(p.pid),Path('/proc/sys/kernel/random/boot_id').read_text().strip(),src)
    (q/'seal_and_next_event').touch();p.wait(timeout=5)
    self.assertTrue(select.select([f,owner],[],[],0)[0])
    with self.assertRaises(ProcessLookupError):W.wait_activity(f,owner,0)
   finally:
    p.wait(timeout=5);os.close(f)
    if owner is not None:os.close(owner)

if __name__=='__main__':unittest.main()
