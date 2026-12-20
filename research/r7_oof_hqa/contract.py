"""Immutable scientific assets; no host state is written at import."""
import hashlib, importlib, importlib.util, json, math, os, re, sys, time, uuid
from pathlib import Path
ROOT=Path.home()/'projects/mmd'
TX=ROOT/'runs/research/astra-h2x-step52-e10-20261219a'
ADM=ROOT/'runs/research/astra-h2x-gpu-admit-20261219a'
LEG=ROOT/'runs/research/astra-h2detr-h600-prep-20261218a'
ID='astra-h2x-e10-oof-hqa-paired-20261220a'
OWNER='Sentinel_eb9a5535709c819188a24e222bcd2526'
PREDECESSORS=((238,'astra-round7-yolo26m-e40-p2-20261220a'),(239,'astra-round7-yolo26m-e40-stock-20261220a'))
RUN=ROOT/'runs/research'/ID
SOURCE=RUN/'source'
PY=Path.home()/'miniconda3/envs/fusion/bin/python'
QUEUE=ROOT/'runs/ops/training-queue/state.json'
LOCK=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
HOST=ROOT/'runs/ops/recovery-memory-v1-20261218a/admission.py'
HOST_SHA='8eb2ff11951dd32dc4b09abfd09b5bae6a08848889b02f65f8711ec4a9d34042'
G=1<<30
LIMIT=dict(gpu_s=1920,cpu_s=3300,wall_s=3300,host_max=9*G,cuda_reserved=int(6.5*G),
           new_disk=int(2.5*G),swap=0,cpu_threads=1)
START=7000
TARGET=7700
ORDER=(('PLACEBO','fit'),('HARD','fit'),('PLACEBO','export'),('HARD','export'))
CK=TX/'checkpoints/epoch-10.ckpt'
CK_SHA='d1b09466a0a45869d58207b8bed6b16cdfb24825b40d18a2c9e20390d52906fc'
CK_SIZE=857406040
PAIR_SHA='7c4200e17d5225d3c5aea51974696272a29a445844033cdcc7939d280e3d592e'
H600=(ROOT/'.e02-split/multimodal_val_30.txt','eff91a912bd953f812860ab6747b2c83f575b08ac9cb68e9f9a83ef32db771aa')
TRAIN=(ROOT/'.e02-split/multimodal_train_70.txt','096e357be43225c1edbc58f7c416571bcbf6f1308baa623392261af446b602e9')
HIMAGE=(ROOT/'runs/research/astra-codetr-swinb-last-stage-10e-dual-20261218a/h-images-only.json',
        '1a6bf43a5483a918e96246600bc5beaadae40c9defa7779a2d517bf696ce7657')
BASE={
 TX/'source/continuation.py':'6503cebaef7a670b06492e7aa583601051e458984ce3bbe36e41ae9c5348c811',
 TX/'source/runtime.py':'103f5e976a69b6bc382633aa11788f6e6e44c92328269f82c8355a26e0d6914d',
 TX/'checkpoints/epoch-10.reader.json':'985d6e70b81dfbf29a400bd49a7eac3ed1ee9f81f67b10c9acc132d1badef715',
 TX/'train-done.json':'82f540b20779f22d07f96597e37c2c5c49a834b0b6b4569316defa1878817383',
 ADM/'source/admit_step.py':'3246b0180f195b4437bb436743ecd72269fae246843df198c93c504c7863e589',
 ADM/'source/preflight.py':'5e71319b937727ebede52d1e68d44269b68356d3a81ac1383ddded10961588fa',
 LEG/'native.py':'c3b1daa265308e099e1b869b4a9846d35696ca7af49320a3c0c2e763c224d055',
 LEG/'h2_h600.py':'88995a93d20bcee3e7dfdcd5f446950ec6de9cd12f27f720b4ecec4f1b513c14',
}
FILES={'contract.py','child.py','dispatch.py','assignment.py','identity.py','pair_bank.py'}
def need(ok,msg):
    if not ok:raise RuntimeError(msg)
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def pin(x,d):
    need(Path(x).is_file() and not Path(x).is_symlink() and sha(x)==d,'pinned identity changed: '+str(x))
    return Path(x)
def sync(p):
    d=os.open(p,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(d)
    finally:os.close(d)
def write(p,obj):
    q=p.with_name('.'+p.name+'.'+uuid.uuid4().hex+'.pending')
    with q.open('x') as f:
        json.dump(obj,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    os.link(q,p);sync(p.parent);q.unlink();sync(p.parent)
    return sha(p)
def module(p,name):
    s=importlib.util.spec_from_file_location(name,p)
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def fusion():
    need(sys.platform=='linux' and Path(sys.executable)==PY and Path(sys.prefix)==PY.parent.parent and
         sys.version_info[:2]==(3,10),'absolute canonical TX fusion only')
def old_stock():
    for p,d in BASE.items():pin(p,d)
    v=read(TX/'train-done.json');r=read(TX/'checkpoints/epoch-10.reader.json')
    need(CK.stat().st_size==CK_SIZE and not CK.is_symlink() and r['checkpoint_sha256']==v['latest']['sha256']==CK_SHA
         and r['optimizer_steps']==v['optimizer_steps']==START and v['status']=='E10_COMPLETE','ordinary E10 provenance')
    sys.path.insert(0,str(TX/'source'))
    c=importlib.import_module('continuation')
    need(Path(c.__file__)==TX/'source/continuation.py' and Path(c.R.__file__)==TX/'source/runtime.py' and
         Path(c.A.__file__)==ADM/'source/admit_step.py','shadowed stock imports')
    return c
def dataset():
    def names(t):
        p=pin(*t)
        return [Path(l.replace(chr(92),'/')).stem for l in p.read_text().splitlines() if l.strip()]
    st,tr=names(H600),names(TRAIN)
    blob=read(pin(*HIMAGE))
    need(set(blob)=={'scope','visible_root','images'} and all(set(x)=={'id','file_name','height','width'} and
         Path(x['file_name']).name==x['file_name'] for x in blob['images']),'not images-only H600')
    im={Path(x['file_name']).stem:x for x in blob['images']}
    need(len(st)==len(set(st))==len(im)==600 and len(tr)==len(set(tr))==1400 and set(im)==set(st)
         and not set(st)&set(tr),'H600/Train1400 filename contract')
    return im,st
def authority(digest):
    p=read(pin(RUN/'approval.json',digest))
    need(p['task_id']==ID and p['scope']=='ONE_HQA_PAIRED_E10_700_LOCKED_H600' and p['user_approved'] is True
         and p['authorization']==OWNER and p['budget']==LIMIT
         and p['start_checkpoint_sha256']==CK_SHA and p['pair_sha256']==PAIR_SHA,'no exact later approval')
    w=p['window']; now=time.time()
    need(set(w)=={'not_before_utc','hard_stop_utc'} and all(type(x) in (int,float) and math.isfinite(x) for x in w.values())
         and w['not_before_utc']<w['hard_stop_utc'],'finite authorized window required')
    worker=Path(p['native_worker']).resolve(strict=True)
    need(worker.is_relative_to((ROOT/'runs/ops/training-queue').resolve()) and worker.name=='queue.py',
         'worker state not original native queue root')
    pin(worker,p['native_worker_sha256'])
    need(p['after']==[x for _,x in PREDECESSORS] and re.fullmatch(r'[0-9a-f]{64}',p['parity_receipt_sha256']),
         'exact signed later authorization, both YOLO predecessor IDs and original numeric preflight required')
    return p
def spec(digest):
    a=authority(digest)
    return dict(id=ID,directory=str(RUN/'fifo'),cwd=str(ROOT),gpu=True,authorized=True,authorization=a['authorization'],
       after=a['after'],terminal_receipt=str(RUN/'gpu-terminal.json'),
       stages=[dict(name='hqa_paired_exact_ordinary_fit_then_h600_exports',argv=[str(PY),'-Bu',str(SOURCE/'dispatch.py'),'run',digest])],
       env=dict(CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',PYTHONPATH='',
                OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'))
def check_review(a,digest):
    z=read(RUN/'independent-review.json')
    need(z['outcome']=='INDEPENDENT_HQA_PAIRED_NATIVE_PASS' and z['authorization']==a['authorization']
         and z['approval_sha256']==digest and z['start_checkpoint_sha256']==CK_SHA
         and z['pair_sha256']==PAIR_SHA and z['parity_receipt_sha256']==a['parity_receipt_sha256']
         and set(z['files'])==FILES and
         pin(RUN/'fifo-spec.json',z['fifo_spec_sha256']) and read(RUN/'fifo-spec.json')==spec(digest),'exact later independent review required')
    for k,h in z['files'].items():pin(SOURCE/k,h)
    parity=read(pin(RUN/'parity-receipt.json',z['parity_receipt_sha256']))
    need(parity['outcome']=='PASS_HQA_ARCHIVE25_TRACES'
       and parity['exact']=={k:{'E10':16,'REF':16} for k in ('P2E2','P13E2')}
       and parity['no_label_no_ap_no_gpu'] is True and parity['no_train'] is True
       and parity['python']==str(PY) and parity['indices']==[19+i*37 for i in range(16)],
       'true original 25-stream no-label exact 16x4 preflight required, never 27-route substitute')
    return z

def predecessor_receipts(q,current):
    this_physical=[i for i,r in enumerate(q['tasks'],1) if r is current]
    need(len(this_physical)==1 and this_physical[0]>PREDECESSORS[-1][0],
         'owner required physical append only after both YOLO tasks')
    proofs=[]
    for pos,ident in PREDECESSORS:
        t=q['tasks'][pos-1]; z=t.get('release_proof') or {}; k=z.get('kernel_gpu_lock') or {}
        need(t['spec']['id']==ident and t['spec'].get('gpu') is True
          and t['status'] in ('done','failed','interrupted') and t.get('pid') is None and t.get('finished')
          and z.get('safe') is True and k.get('safe') is True and k.get('kernel_reacquired_after_prior_handle_closed') is True
          and not (z.get('gpu') or {}).get('compute_apps',None)
          and (z.get('gpu') or {}).get('compute_apps')==[],
          'actual earlier YOLO native terminal & driver/lock release is required, not queued/hold or skipped proof')
        proofs.append({'physical_fifo':pos,'id':ident,'status':t['status'],'finished':t['finished'],
          'formal_terminal':t.get('formal_terminal'),'native_release_proof':z})
    return proofs
