"""CPU-only, immutable result outputs. Nothing here requests inference or reads labels."""
import gzip
from hashlib import sha256
import json,os,stat
from pathlib import Path

def key(s):return (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)

def fsync_dir(path):
    fd=os.open(path,os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)

def same_inode(p):
    h=sha256()
    with os.fdopen(os.open(p,os.O_RDONLY|os.O_NOFOLLOW),'rb') as f:
        s=os.fstat(f.fileno());assert stat.S_ISREG(s.st_mode) and s.st_size>0
        for block in iter(lambda:f.read(2<<20),b''):h.update(block)
        assert key(s)==key(os.fstat(f.fileno()))==key(p.stat(follow_symlinks=False))
    return dict(sha256=h.hexdigest(),bytes=s.st_size)

def temp_path(p):return p.with_suffix(p.suffix+'.pending')
def _put(p,data):
    k=temp_path(p)
    with k.open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
    return k
def _seal(k,p):
    os.link(k,p)
    fsync_dir(p.parent)
    k.unlink()
    fsync_dir(p.parent)
def atomic_json(p,d):
    k=_put(p,(json.dumps(d,indent=2,sort_keys=True,allow_nan=False)+'\n').encode())
    assert json.loads(k.read_bytes())==json.loads(json.dumps(d,allow_nan=False))
    _seal(k,p)
    return same_inode(p)

def save_prediction(p,boxes,stems):
    if list(boxes)!=list(stems) or len(set(stems))!=len(stems):raise ValueError('prediction stem coverage/order')
    out={k:[[int(b.category),*map(float,b.xywh),float(b.confidence)] for b in v] for k,v in boxes.items()}
    for v in out.values():
        assert len(v)<=100 and all(len(x)==6 and 0<=x[0]<12 and 0<=x[-1]<=1 for x in v)
    # Reuse canonical e05/r38_r39 byte serialization.
    stage=_put(p,gzip.compress(json.dumps(out,allow_nan=False).encode(),mtime=0))
    with gzip.open(stage,'rt') as f:check=json.load(f)
    if list(check)!=list(stems) or check!=out:raise ValueError('candidate staged full JSON readback differs')
    a=same_inode(stage)
    _seal(stage,p)
    assert same_inode(p)==a
    return dict(name=p.name,images=len(out),rows=sum(map(len,out.values())),**a)

def check_sealed_dir(d,*,native_gpu_sha,ref_sha,stems_count=600):
    p=d/'prediction-seal.json'
    stamp=same_inode(p)
    s=json.loads(p.read_bytes())
    if (s['outcome']!='C4_ALL_PREDICTION_BANKS_VERIFIED_BEFORE_SCORING' or
        s['native_gpu_receipt_sha256']!=native_gpu_sha or s['ref_prediction_sha256']!=ref_sha or
        set(s['banks'])!={'25','50','100'}):
        raise ValueError('candidate bank seal schema or native scope')
    for k,v in s['banks'].items():
        f=d/f's0-{k}.json.gz'
        if v['name']!=f.name or v['images']!=stems_count or not 0<=v['rows']<=100*stems_count:
            raise ValueError('candidate bank shape metadata')
        if same_inode(f)!={x:v[x] for x in ('sha256','bytes')}:raise ValueError('candidate bank changed after sealing: '+k)
    assert same_inode(p)==stamp
    return stamp['sha256']
