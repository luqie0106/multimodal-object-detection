"""Proposed #82 transport-only shim; NOT installed in the live FIFO."""
import hashlib,json,math,os,re,subprocess,time,sys
from pathlib import Path

ROOT=Path('/home/luqie/projects/mmd')
HERE=ROOT/'runs/research/mature-replay-20261217a/stage2-recovery'
QUEUE=ROOT/'runs/ops/training-queue/state.json'
LOCK=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
ID='mature-endpoints-stage2-recovery-20261217a'
UNIT='mmd-'+ID+'.service'
AUTH='Sentinel_eb2520cb917481918a1c43893fe9fd17'
SOURCE='09cdc0f8a95ac6a12659857ce30e48f67cc6590617a7bf764d3f590cb46e6777'
CONTROL='a2120aa63b8caf5aab441098a8fc9b8388a2c6d5101d256b9de6de92cfd0421a'
BASE='8b0fdfc9ebe47a28b9dcf1a705476e6a2872eb70dcec73b67ba8745c0a91ceea'
PRIMARY='8164ac84b28589352fcb999ba1b31286b2bafd6cd3791adde020f9a2044d21ad'
PRIMARY_PATH='results/primary-metrics.json'
PRED_PATH='results/primary-predictions.json'
PRED='0cd20bb0627c49774d803168675abc93a351783abd66cdedc7f9ceaccf258932'
CPU_FIRST='6044915feef8342b2e4edcb55aad4e99fb71ca3e5d0f2ddc8a95d39a3804c736'
CPU_PRIMARY='8f668583819ad02337e5c80142cc107a3c9d5fa75fa3ef16ba813c248aeb3d15'
CPU_FIRST_SOURCE='4c182987177da4fcdd0f6dfa06ac206922494ecb2e268e4c13f6ca30a3a3f2d0'
K=ROOT/'runs/research/astra-k-transfer-20261217a'
K_ID='astra-k-transfer-20261217a'
K_CONTROL='2a40d9fe63127354bdc62317ef66620fc8bc78801f3a69f7dfe9cdc7cbcd7cf4'
K_SCORE='c2e523f2a123316db034e2ee9974dc06c8b626fb614e7492a2bc6ba16263a411'
K_SPEC='82f3bdda34063adbff623d8790afc22c218f620be6cfe51b72f059e047249521'
COMPLETE_GROUPS={'primary','dcr','cmga','q','g'}
LIMITS={'cpu_s':6000.0,'wall_s':5400.0,'gpu_s':1800.0,'ram':8589934592,'disk':4294967296,'vram_mib':7168.0}
PHASE_GROUPS={'score-primary','score-q','score-g','export-dcr','score-dcr','export-cmga','score-cmga'}

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()
def read(p):return json.loads(p.read_text())
def must(ok,why):
 if not ok:raise AssertionError(why)
def number(v,lo,hi):
 return type(v) in (int,float) and math.isfinite(v) and lo<=v<=hi

def contract(note,r,base,pred,rmetrics,sidecars,ids,exited,digests,now,outer):
    # Original controller result and outer exit must agree in all cases, including a
    # previously written dispatch.json whose old short path can lie about COMPLETE.
    must(ids==[ID],'not current sole FIFO claim')
    must(exited,'original unit, descendants, lock or GPU context may remain')
    must(note['approval']==r['approval']==AUTH and note['unit']==r['unit']==UNIT,'wrong owner or unit')
    term=r['result']
    must(term==note['result'] and term in ('COMPLETE','PARTIAL','ENGINEERING_STOP'),'unknown scientific outcome')
    if term=='COMPLETE':must(note['exit']==outer==0,'COMPLETE requires successful original controller')
    else:must(note['exit']==outer==1,'unknown outer or original failure')
    must(number(note['begin'],1,now) and number(note['end'],note['begin'],now)
         and number(digests['complete_mtime'],note['begin']-1.,note['end']+1.),'stale or unsealed completion')
    must(note['receipt_sha256']==digests['complete'],'dispatch is not for this complete.json')
    must(r['original_receipt_sha256']==digests['base']==BASE and r['original_limit']==LIMITS,'wrong baseline/resource contract')
    must(r['asset_sha'][PRIMARY_PATH]==digests['metrics']==PRIMARY and
         r['asset_sha'][PRED_PATH]==rmetrics['assets']==digests['pred']==PRED,'baseline model ledger drift')
    f,p=sidecars
    must(r['cpu_sidecar_receipt_sha256']==digests['first_sidecar']==CPU_FIRST and
         r['cpu_primary_rescue_sha256']==digests['primary_sidecar']==CPU_PRIMARY,'missing or altered sidecar receipts')
    must(f['source_sha256']==CPU_FIRST_SOURCE and f['result']=='ENGINEERING_STOP' and f['emitted']=={},
         'first sidecar cannot be used as successful output')
    must(p['source_sha256']==SOURCE and p['result']=='COMPLETE' and
         p['emitted']=={'primary':PRIMARY},'primary sidecar proof')
    must(all(v['gpu_lock_seconds']==0 and v['swap_max']==0 and number(v['ram_peak'],1,LIMITS['ram']) for v in sidecars),
         'sidecar resource violation')
    must(pred['scope']=='H600' and pred['images']==600 and len(pred['predictions'])==22,'wrong prediction inventory')
    must(all(k in rmetrics['groups'] for k in ('P2E2/F_A','P13E2/F_A','P2E2/DENSE','P13E2/DENSE',
        'P2E2/RF01','P13E2/RF01','P2E2/DENSE+RF01','P13E2/DENSE+RF01')),'incomplete primary estimands')
    must(all(r[k] is True for k in ('no_retraining','no_test1000','no_production')),'scope violation')
    c=r['cumulative']
    for key,cap in [('cpu_core_seconds','cpu_s'),('wall_seconds','wall_s'),('gpu_lock_seconds','gpu_s'),('new_disk','disk')]:
        must(number(r[key],0,LIMITS[cap]) and number(c[key],base[key],LIMITS[cap]),f'invalid cumulative {key}')
        expected=base[key]+f[key]+p[key]+r[key]
        delta=c[key]-expected
        # The frozen controller samples CPU and monotonic wall once for the current
        # stage and again later for its cumulative snapshot. This is measured
        # forward drift only, never a resource cap or negative accounting allowance.
        grace=(min(.75,note['end']-note['begin']) if key=='wall_seconds' else
               min(1.50,2*(note['end']-note['begin'])) if key=='cpu_core_seconds' else 0.)
        must(-1e-7<=delta<=grace+1e-7,f'cumulative {key} omitted prior spend or exceeded sampling tail')
    must(number(r['ram_peak'],1,LIMITS['ram']) and str(r['swap_peak']).strip() in ('0','max=0'),'resource violation')
    mem=dict(v.split() for v in r['memory_events'].splitlines())
    must(all(mem.get(k)=='0' for k in ('oom','oom_kill')) and mem.get('oom_group_kill','0')=='0','OOM')
    must(set(r['phases'])<=PHASE_GROUPS and set(r['gpu_seconds'])<={'dcr','cmga'},'unknown phase')
    must(abs(sum(r['gpu_seconds'].values())-r['gpu_lock_seconds'])<1e-5,'GPU cost identity')
    for n,v in r['phases'].items():
        must(v['name']==n and number(v['process_peak_gpu_mib'],0,LIMITS['vram_mib']) and
             number(v['cpu_s'],0,LIMITS['cpu_s']) and number(v['wall_s'],0,LIMITS['wall_s']),'invalid phase resource')
        if v['error'] is None:
            must(v['exit']==0,'phase without error has nonzero/unknown exit')
        else:
            must(v['exit']==1 and v['error']=="AssertionError(('formal group process exit', 1))",'unsafe or unknown control error')
    must(not r['errors'],'unknown outer supervisory error')
    if term=='COMPLETE':
        must(all(r['asset_sha'].get('results/'+g+'-metrics.json')==
                 digests['group_metrics'].get(g)!=None and
                 r['asset_sha'].get('results/'+g+'-predictions.json')==
                 digests['group_predictions'].get(g)!=None for g in COMPLETE_GROUPS),'false COMPLETE; missing group digests')
        must(all(x['exit']==0 and x['error'] is None for x in r['phases'].values()),'COMPLETE contains failed phase')
        return 'FULLY_VERIFIED'
    # Other child exit(1) results are UNRESOLVED; neither used nor called harmless.
    # Only K's separately proven PRIMARY_ONLY assets may pass this transport.
    must(digests['k_spec']==K_SPEC and digests['k_control']==K_CONTROL and
         digests['k_score']==K_SCORE,'consumer scope/transport changed')
    return 'PRIMARY_ONLY'


def command(*argv):
 return subprocess.check_output(argv,text=True,timeout=4).strip()
def stopped():
 show=dict(p.split('=',1) for p in command('systemctl','--user','show',UNIT,
       '-p','ActiveState','-p','SubState','-p','MainPID','-p','ControlGroup').splitlines())
 if show.get('ActiveState') not in ('inactive','failed') or show.get('MainPID')!='0':return False
 rels={show.get('ControlGroup',''),f'/user.slice/user-{os.getuid()}.slice/user@{os.getuid()}.service/app.slice/{UNIT}'}
 for rel in rels-{''}:
  cg=Path('/sys/fs/cgroup')/rel.lstrip('/')
  if cg.exists() and ((cg/'cgroup.procs').read_text().strip()
                      or dict(l.split() for l in (cg/'cgroup.events').read_text().splitlines())['populated']!='0'):return False
 sta=LOCK.stat(); wanted=(os.major(sta.st_dev),os.minor(sta.st_dev),sta.st_ino)
 for line in Path('/proc/locks').read_text().splitlines():
  # include waiter rows; the primary row still identifies held locks in all formats.
  nodes=[x for x in line.split() if re.fullmatch(r'[0-9a-f]+:[0-9a-f]+:[0-9]+',x)]
  if nodes:
   a,b,c=nodes[0].split(':')
   if (int(a,16),int(b,16),int(c))==wanted:return False
 return not command('nvidia-smi','--query-compute-apps=pid','--format=csv,noheader')

def live(outer):
    must(outer in (0,1),'unknown original exit code')
    must(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and 'MMD_GPU_LOCK_FD' not in os.environ,'GPU ownership environment')
    must(sha(HERE/'source.json')==SOURCE and sha(HERE/'control.py')==CONTROL,'unfrozen original controller')
    must(sha(HERE/'source.cpu-first.json')==CPU_FIRST_SOURCE,'first sidecar source drift')
    rfile=HERE/'complete.json'; bfile=HERE.parent/'stage2/complete.json'
    pfile=HERE/PRED_PATH; mfile=HERE/PRIMARY_PATH
    a,b=HERE/'cpu-complete.json',HERE/'cpu-primary-complete.json'
    r=read(rfile)
    files={'complete':rfile,'base':bfile,'pred':pfile,'metrics':mfile,'first_sidecar':a,'primary_sidecar':b}
    digests={k:sha(v) for k,v in files.items()};digests['complete_mtime']=rfile.stat().st_mtime
    state=read(QUEUE); ids=[x['spec']['id'] for x in state['tasks']]
    active=[t['spec']['id'] for t in state['tasks'] if t['status']=='running']
    if r['result']=='COMPLETE':
        for suffix,tag in (('metrics','group_metrics'),('predictions','group_predictions')):
            paths={g:HERE/'results'/f'{g}-{suffix}.json' for g in COMPLETE_GROUPS}
            digests[tag]={g:sha(p) for g,p in paths.items()}
        for g in COMPLETE_GROUPS:
            must(read(HERE/'results'/f'{g}-metrics.json')['assets']==digests['group_predictions'][g],
                 f'complete {g} scorer uses different predictions')
    else:
        must(ids.count(ID)==1 and ids.count(K_ID)==1 and ids.index(K_ID)==ids.index(ID)+1,'wrong K successor')
        successor=state['tasks'][ids.index(K_ID)]
        must(successor['status']=='queued' and successor['stage']==0,'K is not an unstarted licensed consumer')
        digests['k_spec']=hashlib.sha256(json.dumps(successor['spec'],sort_keys=True).encode()).hexdigest()
        digests['k_control']=sha(K/'control.py');digests['k_score']=sha(K/'score.py')
    out=contract(read(HERE/'dispatch.json'),r,read(bfile),read(pfile),read(mfile),(read(a),read(b)),
                 active,stopped(),digests,time.time(),outer)
    p=HERE/'transport-gate.json';t=p.with_suffix('.new')
    old_base=read(bfile); first=read(a); rescue=read(b)
    tails={k:r['cumulative'][k]-(old_base[k]+first[k]+rescue[k]+r[k]) for k in
           ('cpu_core_seconds','wall_seconds','gpu_lock_seconds','new_disk')}
    d={'transport':'CONSUMABLE_TERMINAL','qualified_assets':out,'scientific_result':r['result'],
       'verified_positive_sampling_tail':tails,
       'complete_sha256':digests['complete'],'primary_sha256':PRIMARY,'original_exit':outer,
       'decision_time':time.time(),'not_scientific_success':out!='FULLY_VERIFIED',
       'accepted_downstream':None if out=='FULLY_VERIFIED' else K_ID}
    if p.exists():
        old=read(p)
        must(all(old[k]==v for k,v in d.items() if k!='decision_time'),'different existing transport receipt')
    else:
        with t.open('x') as h:json.dump(d,h,indent=2);h.flush();os.fsync(h.fileno())
        t.replace(p)
    print('SEALED_TERMINAL_HANDOFF',r['result'],out,digests['complete'],flush=True)

if __name__=='__main__':
 # RUN is never a mode of the unit itself. This is the next outer FIFO child only.
 must(sys.argv[1:]==['--wrapper'],'prototype requires explicit wrapper mode')
 original=subprocess.run(['/usr/bin/python3','-Bu',str(HERE/'control.py'),'dispatch'],cwd=ROOT)
 try:live(original.returncode)
 except Exception as e:print('TRANSPORT_GATE_DENIED:',repr(e),file=sys.stderr,flush=True);raise SystemExit(original.returncode or 1)
 raise SystemExit(0)
