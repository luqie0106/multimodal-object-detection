"""One fixed candidate-only Swin-B independent auxiliary-head addition review."""
from pathlib import Path
import gzip, hashlib, importlib.util,json,math,os,re,signal,subprocess,sys,time
import numpy as np

ROOT=Path.home()/'projects/mmd'
D=ROOT/'runs/research'
OLD=D/'astra-detector-cpu-20261219a'
PREV=D/'astra-codetr-l6-b10-append-dual-20261218a'
CORE=D/'mature-replay-20261217a/joint/core.py'
QUEUE=ROOT/'runs/ops/training-queue/state.json'
GPU_LOCK=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
READ_SHA=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())

PINS={
 'gpu_end.json':'3e49106a3d7359bedd1e30184d369bbc09757dfe55a843c08c8d0c8595a044b4',
 'gpu.exit':'9a271f2a916b0b6ee6cecb2426f0b3206ef074578be55d9bc94f6f3fe3ab86aa',
 'pool2.exit':'9a271f2a916b0b6ee6cecb2426f0b3206ef074578be55d9bc94f6f3fe3ab86aa',
 'full/converted.json':'56b579e10add9ee3df147075bb52e4c490a95a96ecf3b5086331303680a88c60',
 'full/Q32raw.json.gz':'99022842a959f7b7c10bb333bfa3d2cd57d340168bfc22f13e204d0e308aeb70',
 'full/ATSS.json.gz':'9bb27bd7a16a48934577555b2cc8e6484c3fe830e3afb5de56165bfc75a70ccd',
 'full/ROI.json.gz':'f02d80ef683f4ad7c6d75540c47a31a9c902bdc5ad322fa9cf5c8e721bca318d',
 'pool/P2E2-precision.json':'89de2e1ad468d9203d9ab7b183cb19c36ac12785b7343652f4f14195469f44ff',
 'pool/P2E2-precision.npz':'00620e3393f70c831f4da9a5cfb6d985064169287f50e266e2e91039ce3642da',
 'pool/P13E2-precision.json':'c2dcff062b93e70bd64caea5f793d1f1381d544460b3429fcc8d78946258f24f',
 'pool/P13E2-precision.npz':'184df40450a8373bf120ea6b5a2d708c44988cf165629dfb24ae1e2ea6b7b9de',
}
CORE_SHA='59890746152df9d25786f367b4cd44c51ad08b572ca02e684729448d17a5ebea'
PREV_SHA='9ed0ad9c748fbe45b0e377956a155a4a8913914fe9453b9f78528a74b800fbfd'
UNIT='mmd-b-heads-add2-fixed-20261219a.service'
ORDER=('P13E2','P2E2')
ARMS=(('ATSS_add2',('ATSS',)),('ROI_add2',('ROI',)),('ATSS_ROI_add2_each',('ATSS','ROI')))
WEIGHT=2.0
CPU_CAP=960.0
WALL_CAP=1100.0
MEM_CAP=4<<30
DISK_CAP=int(.40*(1<<30))

class YieldToGPU(Exception):pass

def need(yes,message):
    if not yes:raise ValueError(message)

def pin(p,h):
    need(not p.is_symlink() and p.is_file() and READ_SHA(p)==h,'sealed source mismatch: '+p.name)
    return p

def load(p,name):
    sp=importlib.util.spec_from_file_location(name,p)
    m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
    return m

def publish(path,data):
    import tempfile
    fd,t=tempfile.mkstemp(prefix='.pending-',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:
            f.write(data);f.flush();os.fsync(f.fileno())
        os.link(t,path)
        fd=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
        try:os.fsync(fd)
        finally:os.close(fd)
    finally:os.unlink(t)

def dump(path,obj):
    publish(path,(json.dumps(obj,indent=1,allow_nan=False,default=lambda x:x.tolist())+'\n').encode())

def cgroup():
    p=next(s.split(':',2)[2] for s in Path('/proc/self/cgroup').read_text().splitlines() if s.startswith('0::'))
    need(p.endswith('/'+UNIT),'only bounded independent CPU service')
    d=Path('/sys/fs/cgroup')/p.lstrip('/')
    need(int((d/'memory.max').read_text())<=MEM_CAP and int((d/'memory.swap.max').read_text())==0,'cgroup resource limits')
    return d

def resources(cg,t):
    ops=dict(line.split() for line in (cg/'cpu.stat').read_text().splitlines())
    return dict(cpu_core_seconds=int(ops['usage_usec'])/1e6,wall_seconds=time.monotonic()-t,
       peak_memory_bytes=int((cg/'memory.peak').read_text()),peak_swap_bytes=int((cg/'memory.swap.peak').read_text()))

def lock_owned():
    s=subprocess.run(['/usr/bin/lslocks','--notruncate','-n','-o','PATH'],text=True,capture_output=True,timeout=2,check=True).stdout
    return str(GPU_LOCK) in [x.strip() for x in s.splitlines()]

def guard(cg,t):
    q=read(QUEUE)
    if any(a['status']=='running' and a['spec'].get('gpu') is True for a in q['tasks']) or lock_owned():
        raise YieldToGPU('release this sidecar when the separately approved GPU computation claims the machine')
    mem=int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))*1024
    psi=lambda name,kind:float(next(l.split()[1] for l in Path('/proc/pressure',name).read_text().splitlines() if l.startswith(kind+' ')).split('=')[1])
    z=resources(cg,t)
    if (mem<3*(1<<30) or psi('memory','some')>=1 or psi('io','full')>=1 or
        z['cpu_core_seconds']>=CPU_CAP-8 or z['wall_seconds']>=WALL_CAP-12 or z['peak_swap_bytes']):
        raise TimeoutError('CPU/memory/host pressure exceeds the fixed study envelope')
    return z

def rows_json(pred):
    return {s:[[b.category,*b.xywh,b.confidence] for b in row] for s,row in pred.items()}

def emit(out):
    need(Path.cwd()==ROOT and os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0)=={6},
         'CPU-only original evaluator and one pinned physical core required')
    cg=cgroup();t=time.monotonic();guard(cg,t)
    need(out.is_dir() and not (out/'predictions').exists(),'fresh isolated result namespace')
    s=out/'predictions';s.mkdir(mode=0o700)
    for s0,h in PINS.items():pin(OLD/s0,h)
    need((OLD/'gpu.exit').read_text().strip()==(OLD/'pool2.exit').read_text().strip()=='0','old source terminal incomplete')
    proof=read(OLD/'full/converted.json')
    need(proof['stats']['nativeExactImages']==600 and max(proof['max_errors'][:2])<1e-6,'old query identity proof failed')
    core=load(pin(CORE,CORE_SHA),'old_frozen_mature_core')
    prev=load(pin(PREV/'e6_mature_replay.py',PREV_SHA),'old_l_native_loader')
    from e05_competition_eval import Box,valid_box
    l,_=prev.bank(core)
    def bank(k):
        with gzip.open(OLD/'full'/f'{k}.json.gz','rt') as fp: d=json.load(fp)
        need(set(d)==set(core.stems),k+' has wrong H600 manifest')
        out={}
        for stem,a in d.items():
            n=[Box(int(z[0]),tuple(z[1:5]),z[5]) for z in a]
            need(all(map(valid_box,n)),k+' yielded invalid coordinates')
            out[stem]=core.nms(n,.7)
        return out
    b=bank('Q32raw');tails={k:bank(k) for k in ('ATSS','ROI')}
    need(len(core.stems)==600,'fixed H600 subset identity')
    def replay(s,k,t):
        z=[p[s] for _,p,_ in core.streams]
        row=core.compose(z+[l[s],b[s]]+[tails[v][s] for v in t],s,'REF')['REF']
        need(len(row)<=100 and all(map(valid_box,row)),f'illegal outputs in {k}')
        return row
    bases={};echo={}
    core.OUT=out
    for pool in ORDER:
        guard(cg,t);core.switch(pool)
        initial=core.ww.copy()
        need(len(initial)==25 and initial.sum()==(38.5 if pool=='P2E2' else 42.5),'parent slots/weight differ')
        with np.load(OLD/'pool'/f'{pool}-precision.npz',allow_pickle=False) as f:
            base=dict(f)
        stats=read(OLD/'pool'/f'{pool}-precision.json')
        need(list(base['stems'])==core.stems and np.array_equal(base['ap'][0],stats['ap']) and
             len(base['winners'])==4028 and base['ap'].shape[0]==606,'exact paired baseline or bootstrap identity')
        core.ww=np.r_[initial,(WEIGHT,WEIGHT)]
        for start in range(0,600,150): # exact frozen replay spot-check, not baseline rerun/rescore
            with gzip.open(OLD/'pool'/f'{pool}-precision-{start:03}.json.gz','rt') as g: old=json.load(g)
            stems=core.stems[start:start+30];need(set(old)==set(stems),'archived baseline block wrong stems')
            compare=[stems[j] for j in (0,7,18,29)]
            for stem in compare:
                actual=replay(stem,pool+'-precision-check',())
                need(rows_json({stem:actual})[stem]==old[stem],'Q32 baseline pointwise replay differing')
        core.ww=initial.copy()
        bases[pool]=base;echo[pool]=dict(base=stats['ap'],slots=27,wbf_weight=float(initial.sum()+4),spot_checks=16)
    dump(out/'verified-inputs.json',dict(pins=PINS,core_sha256=CORE_SHA,external_l_sha256=prev.PRED_SHA,
        scorer='existing mature S0 E05/scene bootstrap',baseline=echo,
        arms=dict(ARMS),weight_each_independent_head=WEIGHT,no_repeated_control_or_inference=True))
    reported={}
    for pool in ORDER:
        core.ww=np.array([w for _,_,w in core.streams]);core.switch(pool)
        original=core.ww.copy()
        for arm,extra in ARMS:
            key=f'{pool}-{arm}';guard(cg,t)
            core.ww=np.r_[original,[WEIGHT]*(2+len(extra))]
            print('BEGIN',key,'weights_total',core.ww.sum(),flush=True)
            need(np.array_equal(core.ww[:len(original)],original) and len(core.ww)==27+len(extra),'vote arithmetic')
            pred={}
            for start in range(0,600,30):
                guard(cg,t)
                rows={stem: replay(stem,key,extra) for stem in core.stems[start:start+30]}
                block=out/'predictions'/f'{key}-{start:03}.json.gz'
                publish(block,gzip.compress(json.dumps(rows_json(rows),separators=(',',':'),allow_nan=False).encode(),compresslevel=1))
                pred.update(rows)
                if start%150==0: print('PROGRESS',key,start+30,round(resources(cg,t)['cpu_core_seconds'],2),flush=True)
                need(sum(p.stat().st_size for p in (out/'predictions').glob('*.json.gz'))<=DISK_CAP,'new disk cap')
            core.ww=original
            guard(cg,t)
            actual=core.evaluate(pred,key)
            refs=bases[pool]
            d=dict(core.stat(actual),vs_Q32=core.delta(actual,refs),wbf_total=float(original.sum()+4+2*len(extra)),
                physical_streams=27+len(extra),kept_b_weight=WEIGHT,kept_l_weight=WEIGHT,
                added_rois=list(extra),predictions=600)
            dump(out/(key+'.json'),d)
            reported[key]=d
            print('RESULT',key,float(d['ap'][0]),float(d['vs_Q32']['delta'][0]),flush=True)
    dump(out/'complete.json',dict(outcome='B_SEALED_HEADS_FIXED_INDEPENDENT_ADD2_COMPLETE',
       performed_gpu_inference=False,queued_gpu_or_training=False,test1000=False,postprocess='H600 S0 only',
       report=reported,resources=resources(cg,t)))

if __name__=='__main__':
    import resource
    out=Path(sys.argv[1]).resolve()
    def stop(*_):
        raise TimeoutError('cgroup CPU stop; sealed blocks are retained')
    signal.signal(signal.SIGXCPU,stop)
    resource.setrlimit(resource.RLIMIT_CPU,(int(CPU_CAP)-3,int(CPU_CAP)))
    inside=time.monotonic()
    try:emit(out)
    except Exception as e:
        dump(out/'failure-receipt.json',dict(outcome=('DEFERRED_TO_L_OR_OTHER_AUTHORIZED_GPU' if isinstance(e,YieldToGPU)
             else 'ENGINEERING_OR_RESOURCE_STOP'),reason=repr(e),resources=resources(cgroup(),inside),
             raw_predictions_retained=True,automatic_restart=False,no_GPU=True))
        raise
