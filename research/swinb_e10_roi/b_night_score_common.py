"""Exact original helpers for the Torch-free native ROI scorer."""
import hashlib,json,os
from pathlib import Path

E10_SHA='8d6cbb8eecae731b3bd973aaf48d8919d8bc5a0ecdfb3900bc982f9bbc251ebc'

def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as io:
        for b in iter(lambda:io.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def require(ok,msg):
    if not ok:raise ValueError(msg)

def write_atomic(p,new):
    p=Path(p);tmp=p.with_name('.'+p.name+'.pending')
    with tmp.open('xb') as f:
        f.write(new);f.flush();os.fsync(f.fileno())
    os.link(tmp,p);tmp.unlink()
    d=os.open(p.parent,os.O_DIRECTORY)
    try:os.fsync(d)
    finally:os.close(d)

def j(p):return json.loads(Path(p).read_bytes())

def pub(p,q):write_atomic(p,(json.dumps(q,indent=2,allow_nan=False)+'\n').encode())

def pinned(p,h):
    require(digest(p)==h,"unlocked scoring asset "+str(p))
    return p
