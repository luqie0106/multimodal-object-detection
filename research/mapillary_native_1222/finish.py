"""One-off process handoff, Linux pidfd; no busy polling, registry or extra service."""
from pathlib import Path
import os,sys,subprocess,select,json,ctypes,errno
D=Path.home()/'.local/share/mmd-q-ssd-20261221/dot-mapillary-native-1222';R=Path.home()/'projects/mmd';PY=Path.home()/'miniconda3/envs/fusion/bin/python';assert Path(sys.executable)==PY and Path.cwd()==R and os.environ['CUDA_VISIBLE_DEVICES']==''
def wait(pid):
 libc=ctypes.CDLL(None,use_errno=True);f=libc.pidfd_open(int(pid),0)
 if f<0:
  n=ctypes.get_errno()
  if n==errno.ESRCH:return
  raise OSError(n,os.strerror(n))
 select.select([f],[],[]);os.close(f)
def run(n,args):
 with (D/n).open('xb') as f:subprocess.run([str(PY),'-Bu',str(D/args[0]),*args[1:]],stdout=f,stderr=subprocess.STDOUT,check=True)
for p in sys.argv[1:]:wait(int(p))
assert (D/'before-M.json').is_file() and (D/'donors.json').is_file(),'preserved earlier log, missing complete M/weights'
if not (D/'before-C.json').exists():run('C-1.log',['blind.py','C'])
if not (D/'audit.json').exists():run('scoring-1.log',['score.py'])
assert not (D/'readback.json').exists()
run('readback.json',['verify.py'])
