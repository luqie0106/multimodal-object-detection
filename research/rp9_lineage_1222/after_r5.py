"""Wait for this task's real R5 terminal transition on inotify, not an idle compute worker."""
from h600_rp import ID,ROOT,read,PY,D
import os,ctypes,select,time
p=ROOT/'runs/ops/training-queue/state.json';lib=ctypes.CDLL(None,use_errno=True);fd=lib.inotify_init1(os.O_CLOEXEC|os.O_NONBLOCK)
assert fd>=0 and lib.inotify_add_watch(fd,os.fsencode(p.parent),0x8|0x80)>=0
while True:
 t=[z for z in read(p)['tasks'] if z['spec']['id']==ID];assert len(t)<=1
 if t and t[0]['status']=='done':os.execv(str(PY),[str(PY),'-Bu',str(D/'h600_score.py')])
 if t and t[0]['status'] in ('failed','skipped','blocked','cancelled','interrupted'):print('No full H600: preserved terminal',t[0]['status'],flush=True);break
 select.select([fd],[],[]); 
 while True:
  try:os.read(fd,65536)
  except BlockingIOError:break
