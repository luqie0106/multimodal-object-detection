"""Exact selective CPU read bridges for E1--E4; no candidate reconstruction."""
from pathlib import Path, PurePosixPath
import gzip,hashlib,json
ROOT=Path.home()/'projects/mmd'
RUN=ROOT/'runs/research'
BYP=RUN/'ecdet-x-context-wbf-bypass-20261219a/result'
SCOPE=ROOT/'mmd_r38_r39_v16.json'
SCOPE_SHA='9a80707eaff8d22007a1c7c0338c7a54c408504f4eabde336ce18b680d0bf986'
RF=ROOT/'runs/val/mmd-r12-rf-native/job-20261128-210723/result/candidates.json.gz'
RF_SHA='afc2e94e017b341907d0b561b46605389bbadae357856c92a29abfc5b83af895'
LT=ROOT/'runs/ops/r45-joint-production-20261207/attempt-02/results/prepared/R45Final-nms70.json.gz'
LT_SHA='9fd910aacd82eb5bdece50c0e125d169c142019c02a04d016e3725fc9441ffef'
ANN=ROOT/'runs/data/mmd-r11-coco/train.json'
ANN_SHA='c5447da8e96a149a91bf7fd6007258b99fa7ba01e26193ce26f785dd50b1c694'
G=ROOT/'runs/val/mmd-r4a-scene-reviewed.json'
G_SHA='2f81b0167c74afae5fb2ae193dafdd32b49ffa26d9dcd754158fdb5207e9deb2'
KNOWN={'P2E2':'67878bebd18ba4ff737f78c343d5366c4240ba50b5952d71f55e8a1e37675143',
       'P13E2':'8ed7aa0baee378c4b9ddb5c27faef8d2681915ebecedebd6f80147670230181b'}
BASE_A={'P2E2':.6047046902101043,'P13E2':.6053949445173622}
E05_SHA='22e1ed8895aa9081875fd4385369caa3cf64fad89a6a3bbbd102f1f57ce728a2'
NMS_SHA='57a903a5451e3ab2c4992ed86dc4ed98b4dfe59ee84e1b32a9da1ac82528c394'
SUBMIT_SHA='cdb6f6eef11ee59e5a4c010347c018ad7e7bd2529c7c76c9a3803f559675d702'
HOST=ROOT/'runs/ops/recovery-memory-v1-20261218a/admission.py'
HOST_SHA='8eb2ff11951dd32dc4b09abfd09b5bae6a08848889b02f65f8711ec4a9d34042'

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def verify(p,h):
    if sha(p)!=h:raise RuntimeError('changed same-run input: '+str(p))
    return p

def read(p):
    if p.suffix=='.gz':
        with gzip.open(p,'rt') as f:return json.load(f)
    return json.loads(p.read_text())

def canonical():
    z=read(verify(SCOPE,SCOPE_SHA));r=z['manifest']
    m=verify(ROOT/r['path'],r['sha256'])
    s=[PurePosixPath(x.strip().replace('\\','/')).stem for x in m.read_text(encoding='utf-8-sig').splitlines() if x.strip()]
    assert len(s)==len(set(s))==600
    return z,s

def ec_inputs():
    m=read(verify(BYP/'label-free-seal.json','fead7b9f059ecdf61dc88239a05a2d5cd0fffe07df8d8147e444445913e3b824'))
    assert m['predictions']==KNOWN and m['H600_rows_per_pool']==600 and not m['read_labels_prior']
    return {k:verify(BYP/f'{k}-noGT.jsonl.gz',h) for k,h in m['predictions'].items()}

def actual_witnesses(stems,box,np):
    from r9_cpu.d2_rt_duplicates_lib import nms
    verify(ROOT/'r9_cpu/d2_rt_duplicates_lib.py',NMS_SHA)
    R=read(verify(RF,RF_SHA)); assert set(R)==set(stems)
    # Same fixed old RF ingress, including zero floor; only decode already-sealed rows.
    rf={}
    for s,rs in R.items():
        t=nms([box(q) for q in rs if q[5]>=0.],.7)
        rf[s]=np.asarray([[b.category,*b.xywh,b.confidence] for b in t]).reshape(-1,6)
    del R
    L=read(verify(LT,LT_SHA));assert set(L)==set(stems)
    lt={s:np.asarray(L.pop(s)).reshape(-1,6) for s in stems}
    return rf,lt

def subgroup_inputs(spec,stems):
    f=spec['folds'];doc=read(verify(ROOT/f['path'],f['sha256']))['folds']
    groups={r['stem']:(str(r['scene']),i) for i,fold in enumerate(doc) for r in fold}
    assert set(groups)==set(stems) and len({q[0] for q in groups.values()})==364
    # Existing #197 grouping only; old training IDs, not any label values.
    A=read(verify(ANN,ANN_SHA))['images']; z=read(verify(G,G_SHA))['scene_groups']
    ss={z[k] for im in A if (k:=Path(im['file_name']).stem) in z}
    novel=[s for s in stems if s in z and z[s] not in ss]
    assert len(novel)==145
    return groups,set(novel)
