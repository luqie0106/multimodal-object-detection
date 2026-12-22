"""Bounded-lifetime, sleeping filesystem-event trigger outside R5: GPU never waits for scoring."""
import ctypes,fcntl,json,os,sys,subprocess,time
from pathlib import Path as P
C=ctypes.CDLL(None,use_errno=True);q=P.home()/'projects/mmd/runs/ops/training-queue';name='dot-solo-boxinst-native-3x700-20261222';src=P(__file__).resolve().parent;base=src.parent;job=base/'formal-v4'
lock=open(base/'scoring-trigger.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
fd=C.inotify_init1(0);assert fd>=0 and C.inotify_add_watch(fd,os.fsencode(q),0x0080)>=0
while True:
 data=json.loads((q/'state.json').read_bytes());rows=[v for v in data['tasks'] if v['spec']['id']==name]
 if len(rows)!=1:raise RuntimeError('unexpected queue identity')
 row=rows[0]
 if row['status'] in ('done','failed','interrupted','blocked','skipped','cancelled'):
  if not (job/'r5-complete.json').exists():
   print('No verified handoff; independent assets preserved',row['status'],flush=True);sys.exit(1)
  rec=json.loads((job/'r5-complete.json').read_text());assert rec['outcome']=='SOLO_E1_TRIPLET_BLIND_EXPORT_COMPLETE'
  sys.exit(subprocess.run(['/bin/bash',str(src/'score-queue.sh')]).returncode)
 os.read(fd,16384)
