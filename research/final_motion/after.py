"""Run CPU score once blind exporter has exited and seal exists; no polling."""
from common import *
import ctypes,select
if not (D/'sealed-before-annotations.json').exists():
 pid=int(sys.argv[1]);libc=ctypes.CDLL(None,use_errno=True);fd=libc.pidfd_open(pid,0)
 if fd>=0:
  p=select.poll();p.register(fd,select.POLLIN);p.poll();os.close(fd)
assert (D/'sealed-before-annotations.json').is_file(),'generator ended without seal'
os.execv(sys.executable,[sys.executable,'-u',str(D/'audit.py')])
