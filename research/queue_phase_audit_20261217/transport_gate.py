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

def contract(note,r,base,pred,rmetrics,primary_receipt,ids,exited,digests,now):
 """Verified bytes and host facts supplied by caller; pure tests use isolated fixtures."""
 must(ids==[ID],'not current sole FIFO claim')
 must(exited,'original unit, descendants, lock or GPU context may remain')
 must(note['approval']==r['approval']==AUTH and note['unit']==r['unit']==UNIT,'wrong owner or unit')
 must(note['exit']==1 and note['result']==r['result'] in ('PARTIAL','ENGINEERING_STOP'),
      'unknown process outcome')
 must(number(note['begin'],1,now) and number(note['end'],note['begin'],now)
      and number(digests['complete_mtime'],note['begin']-1.0,note['end']+1.0),'stale or unsealed completion')
 must(note['receipt_sha256']==digests['complete'],'dispatch is not for this complete.json')
 must(r['original_receipt_sha256']==digests['base']==BASE and r['original_limit']==LIMITS,'wrong baseline or resource contract')
 must(r['asset_sha'][PRIMARY_PATH]==digests['metrics']==PRIMARY
      and r['asset_sha'][PRED_PATH]==rmetrics['assets']==digests['pred'],'baseline model ledger drift')
 must(primary_receipt['source_sha256']==SOURCE and primary_receipt['result']=='COMPLETE'
      and primary_receipt['emitted']['primary']==PRIMARY and primary_receipt['gpu_lock_seconds']==0,'primary sidecar proof')
 must(pred['scope']=='H600' and pred['images']==600 and len(pred['predictions'])==22,'wrong prediction inventory')
 must(all(k in rmetrics['groups'] for k in ('P2E2/F_A','P13E2/F_A','P2E2/DENSE','P13E2/DENSE',
        'P2E2/RF01','P13E2/RF01','P2E2/DENSE+RF01','P13E2/DENSE+RF01')),'incomplete primary estimands')
 must(all(r[x] is True for x in ('no_retraining','no_test1000','no_production')),'scope violation')
 c=r['cumulative']
 for key,cap in [('cpu_core_seconds','cpu_s'),('wall_seconds','wall_s'),('gpu_lock_seconds','gpu_s')]:
  must(number(c[key],base[key],LIMITS[cap]),f'invalid cumulative {key}')
  must(number(r[key],0,c[key]-base[key]+1e-5),f'invalid incremental {key}')
 must(number(c['new_disk'],0,LIMITS['disk']) and number(r['ram_peak'],0,LIMITS['ram'])
      and str(r['swap_peak']).strip() in ('0','max=0'),'resource violation')
 mem=dict(x.split() for x in r['memory_events'].splitlines())
 must(all(mem.get(k)=='0' for k in ('oom','oom_kill')) and mem.get('oom_group_kill','0')=='0','OOM')
 must(set(r['phases'])<=PHASE_GROUPS and set(r['gpu_seconds'])<={'dcr','cmga'},'unknown phase')
 must(abs(sum(r['gpu_seconds'].values())-r['gpu_lock_seconds'])<1e-5,'GPU cost identity')
 for p,x in r['phases'].items():
  must(x['name']==p and number(x['process_peak_gpu_mib'],0,LIMITS['vram_mib']) and
       number(x['cpu_s'],0,LIMITS['cpu_s']) and number(x['wall_s'],0,LIMITS['wall_s']),'invalid phase envelope')
  # Only the already observed frozen worker terminal exit(1) is recoverable. An arbitrary
  # assertion, timeout, launch/memory/lock/identity error is NOT transport success.
  must(x['error'] is None or (x['exit']==1 and x['error']=="AssertionError(('formal group process exit', 1))"),
       'unknown/unsafe stage error')
 must(not r['errors'],'unknown outer supervisory error')
 return r['result']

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

def live(case_code):
 must(case_code==1,'unknown original exit code')
 must(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and 'MMD_GPU_LOCK_FD' not in os.environ,'GPU ownership environment')
 must(sha(HERE/'source.json')==SOURCE and sha(HERE/'control.py')==CONTROL,'unfrozen original controller')
 rfile=HERE/'complete.json'; bfile=HERE.parent/'stage2/complete.json'
 pfile=HERE/PRED_PATH; mfile=HERE/PRIMARY_PATH
 ready=HERE/'cpu-primary-complete.json'
 files={'complete':rfile,'base':bfile,'pred':pfile,'metrics':mfile}
 digests={k:sha(v) for k,v in files.items()};digests['complete_mtime']=rfile.stat().st_mtime
 active=[t['spec']['id'] for t in read(QUEUE)['tasks'] if t['status']=='running']
 out=contract(read(HERE/'dispatch.json'),read(rfile),read(bfile),read(pfile),read(mfile),read(ready),
              active,stopped(),digests,time.time())
 p=HERE/'transport-gate.json'
 t=p.with_suffix('.new')
 d={'transport':'CONSUMABLE_TERMINAL','scientific_result':out,'complete_sha256':digests['complete'],
    'primary_sha256':PRIMARY,'original_exit':case_code,'decision_time':time.time(),
    'preserves_results':True,'not_scientific_success':True}
 if p.exists():
  old=read(p)
  must(all(old[k]==v for k,v in d.items() if k!='decision_time'),'different existing transport receipt')
 else:
  with t.open('x') as h:json.dump(d,h,indent=2);h.flush();os.fsync(h.fileno())
  t.replace(p)
 print('SEALED_TERMINAL_HANDOFF_NOT_RESEARCH_SUCCESS',out,digests['complete'],flush=True)

if __name__=='__main__':
 # RUN is never a mode of the unit itself. This is the next outer FIFO child only.
 must(sys.argv[1:]==['--wrapper'],'prototype requires explicit wrapper mode')
 original=subprocess.run(['/usr/bin/python3','-Bu',str(HERE/'control.py'),'dispatch'],cwd=ROOT)
 if original.returncode==0:raise SystemExit(0)
 try:live(original.returncode)
 except Exception as e:print('TRANSPORT_GATE_DENIED:',repr(e),file=sys.stderr,flush=True);raise SystemExit(original.returncode)
 raise SystemExit(0)
