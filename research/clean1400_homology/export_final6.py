"""Six original R4B H600 views from fixed Train1400 Last150: no labels, no scoring."""
import json
from hashlib import sha256
import os
from pathlib import Path
import resource
import sys
from time import monotonic

BASE=Path(__file__).resolve().parent
ROOT=Path.home()/'projects/mmd'
PLAN=BASE/'final6.json'
APPROVAL='Sentinel_e5a978af4dd88191be0ca798bd73c5c9'

def digest(path):
    hf=sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''): hf.update(block)
    return hf.hexdigest()

def verify(path,expect):
    if not path.is_file() or digest(path)!=expect:
        raise ValueError('pinned asset mismatch: '+str(path))

def atomic(path,payload):
    t=path.with_name(path.name+'.tmp')
    if path.exists(): raise FileExistsError(path)
    with t.open('x') as f:
        json.dump(payload,f,indent=2); f.write('\n'); f.flush(); os.fsync(f.fileno())
    t.replace(path)
    fd=os.open(path.parent,os.O_RDONLY); os.fsync(fd); os.close(fd)

def prepare(p):
    if p['approval']!=APPROVAL or p['scope']!='H600_TRAIN1400_FIXED_FINAL_YOLO_BANKS_ONLY':
        raise ValueError('not the exact approved scope')
    for f,h in p['source_files'].items():verify(ROOT/f,h)
    verify(ROOT/'.e02-split/multimodal_val_30.txt',p['holdout_sha256'])
    for ck in p['parents'].values():verify(ROOT/ck['path'],ck['sha256'])
    sys.path.insert(0,str(ROOT))
    import r4b_collect_candidates as c
    from e05_competition_eval import CLASSES
    if c.HOLDOUT_HASH!=p['holdout_sha256'] or len(CLASSES)!=12:
        raise ValueError('changed manifest or class order')
    os.chdir(ROOT)
    ds=Path('datasets/Train2000')
    images,fingerprint=c.inputs('holdout',ds) # no image or label contents on preflight
    if len(images)!=600 or len({x.stem for x in images})!=600 or fingerprint!=p['relative_image_list_sha256']:
        raise ValueError('H600 image fingerprint differs')
    try:
        import ultralytics
        import torch
    except ImportError as ex:
        raise ValueError('missing original Train1400 inference backend') from ex
    if Path(ultralytics.__file__).resolve()!=(ROOT/'ultralytics/__init__.py').resolve():
        raise ValueError('not native Project Ultralytics')
    if torch.cuda.is_initialized():
        raise ValueError('device initialized during metadata preflight')
    runtime=c.runtime_sha256(ROOT)
    return c,torch,ds,images,fingerprint,runtime

def main():
    p=json.loads(PLAN.read_text())
    if sys.argv[1:]==['--cpu-preflight']:
        if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('preflight device must be hidden')
        c,torch,ds,images,imsha,rt=prepare(p)
        print(json.dumps(dict(status='CPU_PRECHECK_ONLY',images=len(images),image_list_sha256=imsha,
            runtime_sha256=rt,torch=torch.__version__,file_hashes_verified=True,cuda_enabled=False),indent=2))
        return
    if len(sys.argv)!=4 or sys.argv[1]!='--export' or os.environ.get('CUDA_VISIBLE_DEVICES')!='0':
        raise ValueError('explicit authorised one-device export required')
    out=Path(sys.argv[2]).resolve()
    if out.parent!=BASE or out.name!='exports' or out.exists(): raise ValueError('wrong or nonempty run destination')
    cutoff=float(sys.argv[3])
    if cutoff<=monotonic() or not os.environ.get('INVOCATION_ID'):
        raise ValueError('persistent service / resource deadline absent')
    c,torch,ds,images,imsha,rt=prepare(p)
    verify(BASE/'cpu-preflight.json',os.environ['CLEAN1400_CPU_PREFLIGHT_SHA256'])
    prior=json.loads((BASE/'cpu-preflight.json').read_text())
    if rt!=prior['runtime_sha256'] or str(torch.__version__)!=prior['torch']:
        raise ValueError('runtime changed since independent CPU preflight')
    out.mkdir(mode=0o700)
    def cpu():
        u=resource.getrusage(resource.RUSAGE_SELF);return u.ru_utime+u.ru_stime
    def disk():
        return sum(x.stat().st_size for x in out.rglob('*') if x.is_file())
    def budget():
        if monotonic()>=cutoff or cpu()>p['limits']['cpu_s'] or disk()>p['limits']['new_disk_bytes']:
            raise ValueError('authorized CPU/GPU/disk exhausted')
        if torch.cuda.is_initialized() and torch.cuda.max_memory_reserved()>(p['limits']['reserved_gib']<<30):
            raise ValueError('reserved memory exceeds 2 GiB')
    # Reuse the original inference, flip reverse and tile ingress; only change endpoint identity
    # and permit two already known whole-image IDs under the dedicated holdout selector.
    for name,ck in p['parents'].items(): c.WEIGHTS[name]=(Path(ck['path']),ck['sha256'])
    actual=[]
    for i,(name,model,imgsz,flip,grid,hist) in enumerate(p['views']):
        budget()
        c.HOLDOUT_CHANNELS[name]=c.Channel(model,imgsz,flip=flip,grid=grid)
        t=monotonic();c0=cpu(); start=None
        class WatchingList(list):
            def __iter__(self):
                nonlocal start
                for j,x in enumerate(super().__iter__(),1):
                    yield x
                    if j in (2,32) or j%16==0: budget()
                    if j==2:start=(monotonic(),cpu())
                    if j==32:
                        s=max(.01,monotonic()-start[0]); usage=max(.01,cpu()-start[1])
                        proj_s=(s/30*568+sum(v[-1] for v in p['views'][i+1:]))*1.20+7
                        proj_cpu=cpu()+1.20*usage/30*(568+600*(len(p['views'])-i-1))
                        receipt=dict(view=name,first_images=32,scope='first32_reused',projected_gpu_remaining_s=proj_s,
                           projected_cpu_total_s=proj_cpu,actual_reserved_bytes=torch.cuda.max_memory_reserved(),
                           time_seen_s=monotonic()-t,cuda_initialized=torch.cuda.is_initialized())
                        atomic(out/(name+'.admission.json'),receipt)
                        if monotonic()+proj_s>cutoff or proj_cpu>p['limits']['cpu_s']:
                            raise ValueError('projected original hard budget cannot be admitted')
        c.inputs=lambda scope,dataset: (WatchingList(images),imsha) if scope=='holdout' and dataset==ds else (_ for _ in ()).throw(ValueError('forbidden scope'))
        c.collect_channel('holdout',name,ds,out,'0',None)
        side=out/'candidates'/f'{name}.json'
        seal=json.loads(side.read_text())
        if seal['status']!='complete' or seal['checkpoint_sha256']!=p['parents'][model]['sha256'] or seal['image_count']!=600:
            raise ValueError('outgoing bank identity changed')
        budget()
        actual.append(dict(view=name,sidecar_sha256=digest(side),capture=seal,wall_s=monotonic()-t,cpu_s=cpu()-c0))
        torch.cuda.empty_cache()
    atomic(out/'complete.json',dict(status='SEALED_SIX_TRAIN1400_FINAL150_H600_BANKS',head_applied=False,
        scored=False,test1000_read=False,cuda_device='0',systemd_invocation=os.environ['INVOCATION_ID'],
        manifest_sha256=digest(PLAN),runtime_sha256=rt,images=600,views=actual,cpu_s=cpu(),disk_bytes=disk()))

if __name__=='__main__':main()
