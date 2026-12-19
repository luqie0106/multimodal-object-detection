"""Frozen-only L E6 H600 lineage and admission contract."""
import hashlib,importlib.util,json,os,shutil,sys,time
from pathlib import Path

ROOT=Path.home()/'projects/mmd'
D=Path(__file__).resolve().parent
OUT=D.parent
PRIOR_ID='astra-swinl-e6-h600-precision-20261219a'
RUN_ID=PRIOR_ID+'-r1'
PRIOR_ROOT=ROOT/'runs/research'/PRIOR_ID
PRIOR_TERM='0f654f5bbf771a7330d6060f9cc422cbc456ec9731beb2d90a7c16394a624751'
PRIOR_LOG='20e85b8086a066de76c1871f44551cfa87a49e66c194d78d423d5233e9e7f39d'
GPU_DEBIT=12.211689546755679
Q=ROOT/'runs/ops/training-queue'
QUEUE=Q/'state.json'
LEASE=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
GUARD=ROOT/'runs/ops/cpu-sidecar-guard-20261217a'
HOST=ROOT/'runs/ops/recovery-memory-v1-20261218a/admission.py'
GPUENV=ROOT/'.r45-envs/ltdetr/bin/python'
CPUENV=ROOT/'runs/ops/r45-production-20261207/prodenv/bin/python'
E6=ROOT/'runs/research/astra-codino-swinl-train1400-20261218a'
CODE=ROOT/'runs/research/astra-codino-prep-20261217a/v5-fused-msda'
NATIVE=E6/'export/native.jsonl'
MANIFEST=E6/'h600-images-only.json'
ENDPOINT=E6/'train/endpoint.ckpt'
CP='6df1872d992d8e647f1d124ba408d2cdd7c09d65110f301afbbc673c39364482'
OLD_NATIVE='fc86d96b6903b4c12002ed015e428f8f7cac228bfd7678486efa94aff857ad77'
IMAGES='25ae90124ff7b9f7b794fb091f2a3c9aa35ddcec39c391f603f30f0c6692c589'
AUTH='Sentinel_68a8abaf45d8819194132409feba0b5f'
RECOVERY_AUTH='Sentinel_bc959b84259c8191a2c92e9bfba49621'
GPUUNIT='mmd-'+RUN_ID+'-gpu.service'
SCOREUNIT='mmd-'+RUN_ID+'-score.service'
G=1<<30
GPU_TOTAL=480
GPU_S=GPU_TOTAL-GPU_DEBIT
RAM=8*G
VRAM=5*G
DISK=768*(1<<20)
CPU_S=1500
CPU_WALL=2100
CPURAM=5*G
ARMS=('NATIVE','OFFSET','FULL','ATSS','ROI')
HIST=ROOT/'runs/research/astra-codetr-l6-b10-append-dual-20261218a'
CORE=ROOT/'runs/research/mature-replay-20261217a/joint/core.py'
ASSET={NATIVE:OLD_NATIVE,MANIFEST:IMAGES,
       E6/'code/formal.py':'b766617485894711982d6b8e7f04547dc57c15e6c6fefb8b2ae8a8077cd59eeb',
       E6/'code/plan.json':'beb6043f8d6a461ce2b3aac299feb30aa6dd99eb8e167cc82da43c30ea6d566e',
       E6/'native-score.json':'618ae9734f1d1d661155d5baa8519a2fecda844b6759b650c6798daa136e4d0d',
       CODE/'fit.py':'75f8f6d680376ce836b0cb71ad929d610447e763fea1b96506fdadb1e73c6053',
       CODE/'freeze.py':'396492f94daec10b9109395b08deced0086ab78af6f81f2a290df786f4e9f2b8',
       CODE/'ops_bridge.py':'4b195ab5409d313ba0e2195b041b37562bb2301f3c83d16a4cf07653a22a651e',
       CODE/'fused_msda.py':'527013035daaca4c965daf705291d61c79826c061ebe525275aa80efa1368a40',
       CODE/'msda-sm120.cubin':'ddeacd131db7b57e373e2766c27a033b3a1929ed27c84fae2ddb283e6b4508f7',
       CODE/'mmdetection/projects/CO-DETR/codetr/codetr.py':'8a9959b7a563042b10fa2a914ce6fd5cd330232a4edad5ed6785287c97d55b7e',
       CODE/'mmdetection/projects/CO-DETR/codetr/co_dino_head.py':'fac7c5cdb0dff2f93189a54bdf3f9dfba8f4c2b34cad36aafefb649bd7195c4f',
       HOST:'8eb2ff11951dd32dc4b09abfd09b5bae6a08848889b02f65f8711ec4a9d34042'}
POOL_ASSET={CORE:'59890746152df9d25786f367b4cd44c51ad08b572ca02e684729448d17a5ebea',
       HIST/'lb_frozen_mature_replay.py':'54b81d73de645f0df33031a968d84c45c1a5a696a1ec83bd1b6560ebbebb7ec9',
       HIST/'e6_mature_replay.py':'9ed0ad9c748fbe45b0e377956a155a4a8913914fe9453b9f78528a74b800fbfd',
       HIST/'ledger/P2E2-LB.npz':'d558aa03a0879ddcbf5c97cc99f697fe0a93b3e657887bb292221efe410f1a1a',
       HIST/'ledger/P13E2-LB.npz':'6c6fa12f2eb35f1b12230a6015d6b8d5c34e0f43c278dbb52c16c3219c3693cf',
       ROOT/'runs/val/mmd-r9b/joint-v1/truth.json.gz':'3594c504c0e639baf0ffa68aa3a1f0462392aa50733d4341759e8c129a2cc42d'}

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def rd(p):return json.loads(p.read_bytes())
def req(b,m):
    if not b:raise RuntimeError(m)
def ck(p,h):
    req(p.is_file() and not p.is_symlink() and sha(p)==h,'frozen identity mismatch '+str(p))
    return p
def publish(p,d):
    tmp=p.with_name('.'+p.name+'.pending')
    with tmp.open('x') as f:
        json.dump(d,f,sort_keys=True,indent=2,allow_nan=False,default=lambda a:a.tolist())
        f.write('\n');f.flush();os.fsync(f.fileno())
    commit(tmp,p)
def commit(tmp,p):
    os.link(tmp,p);tmp.unlink()
    fd=os.open(p.parent,os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)
def module(p,n):
    s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def cg():
    return Path('/sys/fs/cgroup')/next(l[3:].lstrip('/') for l in Path('/proc/self/cgroup').read_text().splitlines() if l.startswith('0::'))
def resources(c):
    return dict(cpu_s=int(dict(x.split() for x in (c/'cpu.stat').read_text().splitlines())['usage_usec'])/1e6,
        memory_peak=int((c/'memory.peak').read_text()),swap_now=int((c/'memory.swap.current').read_text()))
def source_ck(p,h):
    rel=p.relative_to(CODE) if p.is_relative_to(CODE) else None
    if rel is not None and str(rel) in ('mmdetection/projects/CO-DETR/codetr/co_dino_head.py',
                                        'mmdetection/projects/CO-DETR/codetr/codetr.py'):
        live=CODE.parent/'v2-rpn-f32'/rel
        req(p.is_symlink() and p.resolve(strict=True)==live and not live.is_symlink(),
            'upstream L pinned source symlink target drift')
        return ck(live,h)
    return ck(p,h)
def ready(tag):
    req(Path.cwd()==ROOT and OUT.name==RUN_ID,'wrong isolated work tree')
    p=rd(ck(OUT/'ready.json',tag))
    req(p['auth']==AUTH and p['gpu_hard_s']==GPU_TOTAL and p['remaining_gpu_s']==GPU_S and p['dataset']=='H600 only inference+paired post-S0 score'
        and p['old_e6']==CP and p['cpu_s']==CPU_S and p['cpu_wall_s']==CPU_WALL and p['disk']==DISK,
        'not exact owner-authorized release')
    for n,h in p['files'].items():ck(D/n,h)
    for f,h in ASSET.items():source_ck(f,h)
    return p
def old_release(q):
    a,b=q['tasks'][188:190]
    g=rd(ck(PRIOR_ROOT/'complete.json',PRIOR_TERM))
    gz=ck(PRIOR_ROOT/'gpu.log',PRIOR_LOG)
    req(a['spec']['id']==PRIOR_ID and a['status']=='failed'
      and a['formal_terminal']['sha256']==PRIOR_TERM and a['release_proof']['safe']
      and b['spec']['id']=='swinl-e6-precision-admin-manual-hold-20261219a' and b['status']=='done'
      and b['release_proof']['safe'] and g['export_seal_sha'] is None and g['gpu_lock_s']==GPU_DEBIT
      and g['verified_gpu_release'] and 'ModuleNotFoundError: No module named' in gz.read_text()
      and not any((PRIOR_ROOT/x).exists() for x in ('prefix32.json','five-arms.jsonl.gz','five-arms.jsonl.gz.part','export-seal.json')),
      'not the fresh exact, no-image original import-only terminal')
def recovery_owner():
    p=rd(OUT/'resume-owner-permit.json')
    u=p.get('new_owner_approval','')
    req(set(p)=={'new_owner_approval','old_terminal_sha256','old_lock_s'} and
       u==RECOVERY_AUTH and p['old_terminal_sha256']==PRIOR_TERM
       and p['old_lock_s']==GPU_DEBIT,'no explicit one-time owner authorization tied to the previous debit')
    return u
def live_row():
    q=rd(QUEUE)
    z=[x for x in q['tasks'] if x['status']=='running']
    f=q.get('release_fence') or {}
    token=os.environ.get('MMD_QUEUE_RUN_TOKEN')
    req(len(z)==1 and z[0]['spec']['id']==f['id']==RUN_ID and token and token==z[0]['run_token']==f['token']
        and q['paused'] is False and z[0]['spec']['gpu'] is True,'no unique actual original FIFO GPU fence')
    old_release(q)
    rec=recovery_owner()
    req(z[0]['owner_e6_precision_resume']==rec,'fresh native task not bound to scope approval')
    return z[0],f
def size():
    return sum(k.stat().st_size for k in OUT.rglob('*') if k.is_file() and not k.is_symlink())
