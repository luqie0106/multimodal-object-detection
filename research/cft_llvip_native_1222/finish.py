"""On verified donor handoff, run once; no polling, no GPU, no resubmissions."""
from pathlib import Path
import sys,os,ctypes,errno,select,subprocess
D=Path.home()/'.local/share/mmd-q-ssd-20261221/dot-cft-llvip-1222';P=Path.home()/'miniconda3/envs/fusion/bin/python'
assert Path(sys.executable)==P and os.environ['CUDA_VISIBLE_DEVICES']=='' and Path.cwd()==Path.home()/'projects/mmd'
if len(sys.argv)>1:
 libc=ctypes.CDLL(None,use_errno=True);fd=libc.pidfd_open(int(sys.argv[1]),0)
 if fd>=0:select.select([fd],[],[]);os.close(fd)
 else:assert ctypes.get_errno()==errno.ESRCH
assert (D/'cft-llvip.pt').stat().st_size==413453231
for name,log,artifact in [('blind','native-1.log','before-labels.json'),('score','score-1.log','audit.json'),('verify','readback.json','readback.json')]:
 if (D/artifact).exists():continue
 with (D/log).open('xb') as f:subprocess.run([str(P),'-Bu',str(D/(name+'.py'))],stdout=f,stderr=subprocess.STDOUT,check=True)
