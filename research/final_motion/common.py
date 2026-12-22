from pathlib import Path
import os,json,sys,hashlib
import numpy as np
D=Path.home()/'.local/share/mmd-q-ssd-20261221/dot-motion-private-1222';R=Path.home()/'projects/mmd';W,H=512,288
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def put(p,v):
 b=json.dumps(v,allow_nan=False,sort_keys=True,separators=(',',':')).encode()
 if p.exists():assert p.read_bytes()==b;return
 q=p.with_suffix('.pending')
 with q.open('xb') as f:f.write(b);f.flush();os.fsync(f.fileno())
 assert q.read_bytes()==b;q.replace(p)
def census():
 sys.path.insert(0,str(R/'runs/research/astra-r7-guided-c2-paired-20261220a-temp-off-r2/source'))
 import census
 return census
