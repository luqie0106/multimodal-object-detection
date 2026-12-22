"""Freeze model-independent exact B700 image roster; this process cannot access pixels."""
import hashlib,json,os,sys
from pathlib import Path
R=Path.home()/'projects/mmd';D=Path.home()/'.local/share/mmd-q-ssd-20261221/d-thermal-r18-20261222/payload'
assert Path.cwd()==R and os.environ.get('CUDA_VISIBLE_DEVICES')==''
def checked(p,want):
    b=p.read_bytes(); assert hashlib.sha256(b).hexdigest()==want; return json.loads(b)
B=checked(R/'runs/research/c3r-20261214a/B.json','3a5e334c61ebf374c2dd00e3213503171b71564f71c5ac66ea538074ce12a34a')
S=checked(R/'runs/val/mmd-r4a-scene-reviewed.json','2f81b0167c74afae5fb2ae193dafdd32b49ffa26d9dcd754158fdb5207e9deb2')['scene_groups']
ims=[{k:x[k] for k in ('id','width','height','file_name')} for x in B['images']];del B
assert len(ims)==len({x['id'] for x in ims})==len({x['file_name'] for x in ims})==700
assert all(Path(x['file_name']).name==x['file_name'] and Path(x['file_name']).stem in S for x in ims)
p=D/'b700-image-only.json';o=dict(images=ims,scenes={Path(x['file_name']).stem:str(S[Path(x['file_name']).stem]) for x in ims})
raw=json.dumps(o,separators=(',',':'),allow_nan=False).encode()
if p.is_file(): assert p.read_bytes()==raw
else:
    q=p.with_name(p.name+'.pending-'+str(os.getpid()))
    with q.open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    os.link(q,p);q.unlink()
print('IMAGE_ONLY_B700',len(ims),len(set(o['scenes'].values())),hashlib.sha256(raw).hexdigest(),flush=True)
