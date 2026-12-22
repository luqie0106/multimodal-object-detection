"""Frozen Train1400 B700 roster and atomic filing helpers."""
import hashlib,json,os
from pathlib import Path
ROOT=Path.home()/'projects/mmd'
def need(x,m):
    if not x:raise RuntimeError(m)

def pin(p,h=None):
    k=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):k.update(b)
    k=k.hexdigest()
    if h is not None:need(k==h,'content identity '+str(p))
    return k

def emit(p,z):
    t=p.with_name('.'+p.name+'.'+str(os.getpid()))
    with t.open('x') as f:json.dump(z,f,allow_nan=False,sort_keys=True);f.flush();os.fsync(f.fileno())
    os.link(t,p);t.unlink()

def frames(k):
    # Only the train-side B700 labels' frozen roster and scene metadata are consulted pre-inference.
    p=ROOT/'runs/research/c3r-20261214a/B.json'
    pin(p,'3a5e334c61ebf374c2dd00e3213503171b71564f71c5ac66ea538074ce12a34a')
    ss=ROOT/'runs/val/mmd-r4a-scene-reviewed.json'
    pin(ss,'2f81b0167c74afae5fb2ae193dafdd32b49ffa26d9dcd754158fdb5207e9deb2')
    stems=json.loads(ss.read_bytes())['scene_groups']
    roster=json.loads(p.read_bytes())['images']
    sort=lambda a:hashlib.sha256(('detic-fixed-b700-scene-v1:'+a['file_name']).encode()).digest()
    out=[];sc=set()
    for im in sorted(roster,key=sort):
        s=Path(im['file_name']).stem;q=str(stems[s])
        if q not in sc:out.append(im);sc.add(q)
        if len(out)==k:break
    need(len(out)==k,'cannot freeze desired unique scenes');return out
