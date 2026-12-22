"""Official OmDet-Turbo, R5-gated H600 blind ID-only inference. Zero training."""
import gzip,json,os,statistics,sys,time
from pathlib import Path
from omdet_probe import ART,CLASSES,D,PY,REV,ROOT,SHA,frame,model
from omdet_core import emit,need,pin

LOCK=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
STATE=ROOT/'runs/ops/training-queue/state.json'
TASK_ID='dot62-omdet-native-20261222a-h600'
H600_MAN='eff91a912bd953f812860ab6747b2c83f575b08ac9cb68e9f9a83ef32db771aa'
TRAIN_MAN='096e357be43225c1edbc58f7c416571bcbf6f1308baa623392261af446b602e9'
ENDPOINT='OMDET_TURBO_OFFICIAL_H600_BLIND'
def load(p):return json.loads(p.read_bytes())

def names():
    def from_manifest(name,sha,n):
        p=ROOT/'.e02-split'/name
        pin(p,sha)
        src=[x.strip().replace(chr(92),'/') for x in p.read_text(encoding='utf-8-sig').splitlines() if x.strip()]
        names=[Path(x).name for x in src]
        need(len(src)==n and len({Path(x).stem for x in names})==n and all('/datasets/Train2000/visible/' in x for x in src),'strict RGB filename axis')
        return names
    train=from_manifest('multimodal_train_70.txt',TRAIN_MAN,1400)
    held=from_manifest('multimodal_val_30.txt',H600_MAN,600)
    need(not set(map(lambda x:Path(x).stem,train))&set(map(lambda x:Path(x).stem,held)),'non-overlap Train1400/H600')
    return held

def r5_guard():
    need(Path(sys.executable)==PY and Path(sys.prefix)==PY.parent.parent and Path.cwd()==ROOT and os.getenv('CUDA_VISIBLE_DEVICES')=='0','canonical Fusion GPU')
    need('mmd-training-queue.service' in Path('/proc/self/cgroup').read_text(),'real R5 service')
    fd=int(os.environ['MMD_GPU_LOCK_FD']);token=os.environ['MMD_QUEUE_RUN_TOKEN'];need(token and os.path.samefile('/proc/self/fd/'+str(fd),LOCK),'real exclusive GPU file')
    need(any('FLOCK' in s and 'WRITE' in s for s in Path('/proc/self/fdinfo/'+str(fd)).read_text().splitlines()),'R5 held GPU lock')
    for _ in range(50):
        state=load(STATE);f=state.get('release_fence') or {}
        rows=[r for r in state['tasks'] if r['spec']['id']==TASK_ID and r['status']=='running']
        if len(rows)==1 and f.get('id')==TASK_ID and f.get('gpu') is True and f.get('token')==token==rows[0].get('run_token') and rows[0]['spec']['authorized'] is True and rows[0].get('pid')==os.getpid()==f.get('pgid'):
            return
        time.sleep(.1)
    raise RuntimeError('actual R5 task has no live eligible GPU lease')

def cpu_gate():
    e=load(D/'cpu-real32-offline-audit.json')
    q=load(D/'cpu-reload-aggregate.json')
    need(e['gpu'] is False and e['images']==32 and e['sealed_before_label_scoring'] and e['independent_load_sha256']==pin(D/'cpu-reload-aggregate.json') and
         q['outcome']=='INDEPENDENT_EXACT_NATIVE_ROWS' and q['safetensors_sha']==SHA,'real verified CPU prerequisite')
    hits=e['results']['correct_source_only_vs_old_any']
    cls=e['results']['typed_evidence_old_box_wrong_class_or_low_score']
    need(any(v['gt']>0 for v in [*hits.values(),*cls.values()]),'no typed independent evidence in preflight')
    return pin(D/'cpu-real32-offline-audit.json')

def main():
    r5_guard()
    cpu_proof=cpu_gate()
    import torch
    from PIL import Image
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    need(torch.cuda.device_count()==1 and '5050' in torch.cuda.get_device_properties(0).name,'expected one RTX5050')
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(False)  # observer: use exact stock FP32 path without forced operations
    axis=names();out=ART.parent/'h600-stock';out.mkdir(mode=0o700,exist_ok=True)
    t0=time.monotonic();m,pr,meta=model(True)
    base=dict(manifest=H600_MAN,model=SHA,revision=REV,classes=list(CLASSES),threshold=.30,nms=.50,view='id')
    bank={};secs=[]
    lease=(os.getenv('MMD_PAUSE_FILE'))
    for first,last in [(0,8),*((i,min(i+25,600)) for i in range(8,600,25))]:
        if lease and Path(lease).exists():return 75
        chunk=out/f'chunk-{first:03d}.json'
        rows_axis=[Path(x).stem for x in axis[first:last]]
        if chunk.exists():
            got=load(chunk)
            need(got['scope']==base and set(got['rows'])==set(rows_axis),'existing exact candidate slice identity')
        else:
            got=dict(scope=base,rows={},seconds=[])
            for n,key in zip(axis[first:last],rows_axis):
                path=ROOT/'datasets/Train2000/visible'/n
                with Image.open(path) as im:w,h=im.size
                rows,_,s=frame(m,pr,path,h,w,True)
                got['rows'][key]=[r[:6] for r in rows]
                got['seconds'].append(s)
            torch.cuda.synchronize()
            emit(chunk,got)
        secs+=got['seconds'];bank.update(got['rows'])
        mem=torch.cuda.max_memory_reserved()
        print(json.dumps(dict(native_images=len(bank),rows=sum(map(len,bank.values())),median_forward_s=statistics.median(secs),reserved_bytes=mem,
                             allocated_bytes=torch.cuda.max_memory_allocated(),wall_s=time.monotonic()-t0)),flush=True)
        if first==0:
            need(sum(map(len,bank.values()))>0,'official GPU first8 yielded no rows')
            need(statistics.median(secs[1:])*600/60<=30,'first8 measured forward projected above owner-approved short GPU validation')
        need(mem<=7.6*2**30,'reserved exceeds current frozen target; retained completed chunks')
    need(len(bank)==600,'no partial H600 official bank')
    b=out/'native.json.gz'
    if not b.exists():
        t=b.with_name('.'+b.name+'.'+str(os.getpid()))
        with t.open('xb') as f:
            f.write(gzip.compress(json.dumps(bank,allow_nan=False,separators=(',',':')).encode(),mtime=0))
            f.flush();os.fsync(f.fileno())
        os.link(t,b);t.unlink()
    with gzip.open(b,'rt') as f:need(json.load(f)==bank,'independent bank file readback')
    p=D/'complete.json'
    q=dict(meta,outcome=ENDPOINT,images=600,manifest_sha256=H600_MAN,raw_sha256=pin(b),labels_read=False,training=False,
           native_view='id',weight_sha256=SHA,cpu_prerequisite_sha256=cpu_proof,wall_s=time.monotonic()-t0,
           gpu_reserved_bytes=torch.cuda.max_memory_reserved(),gpu_allocated_bytes=torch.cuda.max_memory_allocated())
    if p.exists():
        earlier=load(p);need(all(earlier[k]==q[k] for k in ('outcome','manifest_sha256','raw_sha256','weight_sha256','cpu_prerequisite_sha256')),'validated immutable prior receipt')
    else:emit(p,q)
    return 0

if __name__=='__main__':sys.exit(main())
