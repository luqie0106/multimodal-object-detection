"""SIB-1 frozen inputs and output boundaries, shared without torch import."""
from pathlib import Path
import hashlib, json, os, re

ROOT=Path.cwd().resolve()
SRC=Path(__file__).resolve().parent
JOB=SRC.parent
RUN=ROOT/'runs/research'
ID='sib1-exemplar-sibling-20261216a'
APPROVAL='Sentinel_9223e9f757248191ba33c965980e629e'
PROTOCOL='65a7c73a01b8c8dbf6c61d287537bff5628e3e82'
GPU_ENV=RUN/'kiro-round14-s3-20261213a/venv'
CPU_ENV=ROOT/'runs/ops/r45-production-20261207/prodenv'
CKPT=ROOT/'weights/sam3/sam3.pt'
CKSHA='9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e'
HUMAN=('person','boat','animal','seat','sign','bicycle','car','ball','light','garbage can','uav','tricycle')
ARMS=('N','E')
BUDGET=dict(gpu_s=1320,cpu_s=2520,wall_s=2280,ram=10*2**30,reserved=int(6.9*2**30),disk=2**30)
REQ=RUN/'sib0-exemplar-sibling-20261216a/requests.json'
REQSHA='9b656b9c4fc61977ca2ee3e8cf1d752d207b6409c5feb06042417c41b562092a'
BMAN=RUN/'c3r-20261214a/B.txt'
BMANSHA='c3db56cf1475eebc3890e989c66e6aecd8bbe5a4c73a74edb5eca79a60e7253c'
SRC_SHA={
 'model_builder.py':'60cef72b1f7e4a2162d1c3f1ad2c0451bbbdc10e3484433a9aa2d016fed6b448',
 'model/sam3_image.py':'2c20de90fb0b76b01dd437385eb7226f8c3cd4757a4c80cc8dec943dcf46a4a0',
 'model/geometry_encoders.py':'7deb3ea1323cd8377fe5017fe9d1767598d583e0a4c989111c89a30679d10ec4',
 'model/sam3_image_processor.py':'d8738a0efb6138b01c0dc5deceffd29de9e675860a9a1ed3822b08766373333b',
}

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()

def read(path):
    return json.loads(path.read_bytes())

def write(name,value):
    path=JOB/name
    with path.with_suffix('.tmp').open('x') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False,default=lambda x:x.tolist())
        f.write('\n'); f.flush(); os.fsync(f.fileno())
    path.with_suffix('.tmp').rename(path)

def requests():
    assert sha(REQ)==REQSHA and sha(BMAN)==BMANSHA
    doc=read(REQ)
    assert doc['scope']=='B700 unlabelled' and doc['protocol']=='889e2461692d6d2cc58e86a6bc4cbfe56900fc62'
    data=doc['requests']
    assert len(data)==700 and set(data)==set(BMAN.read_text().splitlines())
    assert sum(map(bool,data.values()))==682 and sum(map(len,data.values()))==1366
    for stem,rows in data.items():
        assert stem==Path(stem).name and stem not in {'','.','..'}
        assert len({r[0] for r in rows})==len(rows)<=6
        assert all(0<=c<12 and int(c)==c and 0<=a<x<=1 and 0<=b<y<=1 and .5<=p<=1
                   for c,a,b,x,y,p in rows)
    return data
