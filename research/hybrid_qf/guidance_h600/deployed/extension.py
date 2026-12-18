"""Approved B2 H600 continuation: no fitting, no production, no learned head."""
from __future__ import annotations
import argparse, fcntl, gzip, hashlib, json, math, os, sys, time
from pathlib import Path
from guidance_only import (DENSE_SHA, OLD_B2_SHA, OLD_QF_SHA,
    native_deim_geometry,guidance_only,geometry_guide,checked_pool_arms)
ROOT=Path('/home/luqie/projects/mmd')
RR=ROOT/'runs/research'
THIS=Path(__file__).resolve().parent
RUN=RR/'hybrid-qf-b2-guidance-h600-20261218a'
OUT=RUN/'result'
PREP=THIS/'prepared'
OLD_B2=RR/'hybrid-qf-b2-20261218a'
NRF=RR/'nrf-20261217a'
QF=RR/'qf-detr-20261217a'
CORE=RR/'mature-replay-20261217a/stage2-recovery'
VAL=ROOT/'runs/data/mmd-r11-coco/val.json';TRAIN=VAL.with_name('train.json')
SCENES=ROOT/'runs/val/mmd-r4a-scene-reviewed.json'
AUTHOR='Sentinel_395f146efc9881919b696e323f60c415'
LOCK=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
PIN={OLD_B2/'candidates.json.gz':OLD_B2_SHA,
    QF/'predictions.json.gz':OLD_QF_SHA,
    VAL:'0c57974a0a4e56f102a8da8deffcb10e99875bccddc73449291139133ade304d',
    TRAIN:'c5447da8e96a149a91bf7fd6007258b99fa7ba01e26193ce26f785dd50b1c694',
    SCENES:'2f81b0167c74afae5fb2ae193dafdd32b49ffa26d9dcd754158fdb5207e9deb2',
    CORE/'exports/F_A/native.json.gz':'4076502caa3ddd5667a3c4f5cec42ea9a8004ca98a110dbb5a6a2b5364a9cb02',
    CORE/'exports/RF0/native.json.gz':'e5393a451501aaacf4acf4ce30b30754190a8c8c2c09f607d45ac4356b4f37e8',
    NRF/'features-DH.pt':'dad118a5414b2167a5c769f4b996604b07aa29c01dc61c621ecbc3cc4f83c45a',
    NRF/'src/extract.py':'fb1784bcad383789fa190e5774bcfda89232d7d12fce75c91adf1a3c064556f5',
    OLD_B2/'src/stage_b2.py':'69805ec44322d9c519ed5e4402e2aacf3c906abceed4f646b67af4151fa15d84',
    OLD_B2/'src/eval_b2.py':'51540db4a48d4d7a10356cb00ef97d46f665d28476a92e53fb3077c0cdfac0e8',
    QF/'src/qf.py':'5eb2f7f461c777af6d6e2eb6a9fa00f42fac5dd6e8f9cd3903d1864259cecac4',
    CORE/'core.py':'4299242d61acc47a0d83d70710de67942832648a2ad225b1435dc2a9035311d9'}
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for u in iter(lambda:f.read(1<<20),b''):h.update(u)
    return h.hexdigest()
def chk(p,h=None):
    assert sha(p)==(h or PIN[p]),('identity',str(p))
    return p
def read(p):
    with (gzip.open if p.suffix=='.gz' else open)(p,'rt') as f:return json.load(f)
def put(p,v):
    def cv(x):
        if hasattr(x,'tolist'):return x.tolist()
        raise TypeError(type(x))
    q=p.with_suffix(p.suffix+'.tmp')
    with (gzip.open if p.suffix=='.gz' else open)(q,'xt',encoding='utf-8') as f:
        json.dump(v,f,separators=(',',':'),allow_nan=False,default=cv);f.write('\n')
    with q.open('rb') as f:os.fsync(f.fileno())
    os.replace(q,p)
def schema(bank, cap, keys):
    assert set(bank)==set(keys)
    for k,rr in bank.items():
        assert len(rr)<=cap and all(len(z)==6 and all(math.isfinite(v) for v in z) and z[0]==int(z[0])
            and 0<=z[0]<12 and min(z[3:5])>0 and 0<=z[5]<=1 for z in rr),k
def prepared(name):
    meta=read(PREP/'complete.json')
    return read(chk(PREP/name,meta['files'][name]))
def prep():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    t=time.monotonic();c=time.process_time()
    PREP.mkdir(mode=0o700)
    def frames(p):
        rows=read(chk(p))['images']
        ret={Path(x['file_name']).stem:x for x in rows}
        assert len(ret)==len(rows)
        return ret
    val=frames(VAL);train=frames(TRAIN)
    assert len(val)==600 and len(train)==1400 and not val.keys()&train.keys()
    old=read(chk(OLD_B2/'candidates.json.gz'))
    keys=sorted(old)
    assert len(keys)==371 and set(keys)<=val.keys()
    missing=sorted(val.keys()-set(keys));assert len(missing)==229
    qf=read(chk(QF/'predictions.json.gz')); assert all(len(v)==3 for v in qf.values())
    native={k:v[0] for k,v in qf.items()}
    n={k:v['NATIVE'] for k,v in old.items()};g={k:v['GUIDANCE'] for k,v in old.items()}
    assert all(n[k]==native[k] for k in n)
    schema(native,100,val);schema(n,100,keys);schema(g,100,keys)
    packed={'members.json.gz':dict(NATIVE=n,GUIDANCE=g),
        'dense_native.json.gz':native,'missing_guides.json.gz':{}}
    for k,f in (('E','F_A'),('R','RF0')):
        raw=read(chk(CORE/'exports'/f/'native.json.gz'))
        assert raw.keys()==val.keys()
        rows={s:raw[s] for s in missing};schema(rows,300,missing)
        packed['missing_guides.json.gz'][k]=rows
        del raw
    groups=read(chk(SCENES))['scene_groups']; known={str(groups[k]) for k in train}
    novel=sorted(k for k in val if str(groups[k]) not in known)
    assert len(novel)==145 and set(novel)<=set(keys) and not set(missing)&set(novel)
    packed['identity.json']=dict(val=val,old=keys,missing=missing,novel=novel,
         witnesses=[keys[i] for i in (0,185,370)],train_image_overlap=0,
         author=AUTHOR,total=600)
    for k,o in packed.items():put(PREP/k,o)
    put(PREP/'complete.json',dict(files={k:sha(PREP/k) for k in packed},
        source=PIN[OLD_B2/'candidates.json.gz'],wall_s=time.monotonic()-t,cpu_s=time.process_time()-c,
        original_audit_measured_cpu_s=8.040267,original_audit_measured_wall_s=4.215,
        train_overlap=0,h371=371,missing=229,GPU_seconds=0))
def lease():
    import torch
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='0'
    fd=int(os.environ['MMD_GPU_LOCK_FD'])
    assert os.path.samestat(os.fstat(fd),LOCK.stat())
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert torch.cuda.device_count()==1 and '5050' in torch.cuda.get_device_name(0)
    torch.cuda.set_per_process_memory_fraction((4<<30)/torch.cuda.get_device_properties(0).total_memory)
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    return float(os.environ['MMD_B2_DEADLINE'])
def control32(i,n,t0,deadline,phase,reserve=0):
    import torch
    assert torch.cuda.max_memory_reserved()<=4<<30 and time.monotonic()<deadline-reserve-3
    if i==32:
        now=time.monotonic();remain=1.2*(now-t0)*(n-i)/32+9+reserve
        put(OUT/(phase+'-admission.json'),dict(verified=i,projected_remaining_s=remain,
            available_s=deadline-now,cuda_reserved=torch.cuda.max_memory_reserved(),pass_gate=remain<=deadline-now))
        assert remain<=deadline-now,('first32 over projected budget',phase,remain,deadline-now)
def deim():
    import torch
    deadline=lease(); t=time.monotonic(); c=time.process_time()
    chk(NRF/'src/extract.py')
    chk(NRF/'features-DH.pt')
    chk(NRF.parent/'r20-lgf-20261215a/D/effective_config.yml',
        '60f304d76decbe2a00541450274c9d7096f8853889b9976dd576d65c945e7a90')
    sys.path[:0]=[str(NRF/'src'),str(ROOT)]
    import extract as ex
    ex.JOB=OUT
    ids=prepared('identity.json');frames=ids['val']; w=ids['witnesses']; m=ids['missing']
    old=torch.load(NRF/'features-DH.pt',map_location='cpu',mmap=True,weights_only=True)
    order=w+m; frames={frames[k]['id']:frames[k] for k in order}
    allrows={}; touched=[]
    for i,(s,x) in enumerate(native_deim_geometry(ex,frames),1):
        assert s==order[i-1]
        if s in w:
            assert x==old[s]['rows'].tolist(),('old NRF D_A exact witness mismatch',i)
            touched.append(s)
        else:allrows[s]=x
        control32(i,len(order),t,deadline,'D',reserve=100.)
    assert touched==w
    schema(allrows,300,m)
    f=OUT/'D-h229.json.gz';put(f,allrows)
    put(OUT/'D-receipt.json',dict(rows_sha=sha(f),images=229,identity_witness_images=len(touched),
        parent=ex.WEIGHTS['D'][1],features_written=False,cuda_reserved=torch.cuda.max_memory_reserved(),
        wall_s=time.monotonic()-t,cpu_s=time.process_time()-c))
def reserve():
    import torch
    deadline=lease();t=time.monotonic();c=time.process_time()
    for p in (QF/'src/qf.py',OLD_B2/'src/stage_b2.py',OLD_B2/'src/eval_b2.py'):chk(p)
    sys.path[:0]=[str(OLD_B2/'src'),str(QF/'src'),str(ROOT)]
    import qf,stage_b2 as b2,eval_b2
    ids=prepared('identity.json'); val=ids['val']; m=ids['missing']
    expected=prepared('dense_native.json.gz'); old=prepared('members.json.gz'); er=prepared('missing_guides.json.gz')
    drec=read(OUT/'D-receipt.json');d=read(chk(OUT/'D-h229.json.gz',drec['rows_sha']))
    assert drec['images']==229 and drec['identity_witness_images']==3
    assert all(set(x)==set(m) for x in (d,er['E'],er['R']))
    model,post,tf=qf.load('cuda')
    n={};g={};meta={}
    for i,k in enumerate(m,1):
        x=geometry_guide(dict(E=er['E'][k],R=er['R'][k],D=d[k]),'cuda')
        a,detail=guidance_only(qf,b2,eval_b2,model,post,tf,val[k],x,expected[k])
        n[k],g[k],meta[k]=a['NATIVE'],a['GUIDANCE'],detail
        control32(i,len(m),t,deadline,'reserve')
    full=checked_pool_arms(n,g,old['NATIVE'],old['GUIDANCE'],set(val),set(ids['old']))
    assert full['NATIVE']==expected
    for kind in ('NATIVE','GUIDANCE'):schema(full[kind],100,val)
    f=OUT/'B2-full-600.json.gz';put(f,full)
    put(OUT/'exposure.json.gz',meta)
    put(OUT/'reserve-receipt.json',dict(merged_sha=sha(f),existing=371,exported=229,native_exact=600,
        native_sha=OLD_QF_SHA,old_B2_sha=OLD_B2_SHA,parent=DENSE_SHA,
        cuda_reserved=torch.cuda.max_memory_reserved(),learned_head_used=False,wall_s=time.monotonic()-t,cpu_s=time.process_time()-c))
if __name__=='__main__':
    assert __debug__ and sys.argv[2:]==[AUTHOR]
    {'prep':prep,'D':deim,'reserve':reserve}[sys.argv[1]]()
