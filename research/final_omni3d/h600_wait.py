"""Kernel-event wait: no periodic poll/SIGPIPE lifetime issue, respect failed R5 exit."""
from h600_register import N,H,R
import ctypes,os,json
L=ctypes.CDLL(None,use_errno=True);fd=L.inotify_init1(os.O_CLOEXEC);assert fd>=0
state=R/'runs/ops/training-queue/state.json'
for folder in (H,state.parent):
 assert L.inotify_add_watch(fd,os.fsencode(folder),0x80|0x8)>=0
while not (H/'gpu-complete.json').is_file():
 task=next(t for t in json.loads(state.read_bytes())['tasks'] if t['spec']['id']==N)
 if task['status'] not in ('queued','running','pending'):raise RuntimeError('GPU task terminal without native receipt: '+str(task['status']))
 os.read(fd,65536)
os.close(fd)
