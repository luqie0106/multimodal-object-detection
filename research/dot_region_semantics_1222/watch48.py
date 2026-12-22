"""Wait for first-48 seal via Linux inotify. No polling and no retraining."""
from pathlib import Path
import os,ctypes,select,subprocess,sys
d=Path(__file__).resolve().parent;q=d/'rows';p=q/'047.sha256'
lib=ctypes.CDLL('libc.so.6',use_errno=True);fd=lib.inotify_init1(os.O_CLOEXEC)
if fd<0 or lib.inotify_add_watch(fd,str(q).encode(),0x00000008)<0:raise OSError(ctypes.get_errno())
while not p.exists() or p.stat().st_size!=65:
    os.read(fd,65536)
os.close(fd)
subprocess.run([sys.executable,'-Bu',str(d/'assess.py'),'48'],check=True)
