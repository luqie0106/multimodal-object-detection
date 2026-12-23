"""Strict #250 H600: exact production S0, no H600 annotations before predictions seal."""
from pathlib import Path
from types import SimpleNamespace
import os,sys,gzip,json,hashlib,math,shutil,time,resource,warnings
R=Path.home()/'projects/mmd';D=Path(__file__).resolve().parent
OLD=R/'runs/research/dot62-exact250-h600-20261221a'
NIGHT=Path.home()/'.local/share/mmd-q-ssd-20261221/cli-night-1222'
P=R/'runs/production/astra-guided-hard-plus2-lb-realhs-20261220a-r2'
L=R/'runs/production/swin-lb-add2-realhs-20261218a-after-sidecar'
C=R/'runs/research/clean1400-base-s0-20261218a'
G=R/'runs/research/astra-r7-guided-c2-paired-20261220a-temp-off-r2/candidate-export'
Q=R/'runs/research/astra-codetr-l6-b10-append-dual-20261218a'
I=R/'runs/research/dot62-h2x-p2-swapguard-20261221a/I'
E=R/'runs/research/astra-h2x-step52-e10-20261219a/h600'
SAM=R/'runs/research/sam-geometry-20261212'
S=SAM/'src/research/sam_geometry_20261212'
H=R/'runs/production/astra-guided-hard-plus2-lb-realhs-20261221a-source'
ARMS={'Z':('Z',),'T':('T',),'C':('C',),'CT':('C','T'),'ZT':('Z','T'),'CZ':('C','Z')}
HEAD='de8913d3781816ebd0369246bd9c7cbafada08d15304b01ab189a5f2dff4fc78'
AUTH='Sentinel_679ccb32757081919c75d57b2d32fee9'
def N(p,msg):
 if not p:raise RuntimeError(msg)
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<21),b''):h.update(b)
 return h.hexdigest()
def pin(p,h):N(len(h)==64 and sha(p)==h,f'hash identity {p}');return p
def rd(p):return json.loads(Path(p).read_bytes())
def gz(p):
 with gzip.open(p,'rt') as f:return json.load(f)
def atomic(p,data):
 N(not p.exists(),f'no overwrite {p}')
 t=p.with_name('.'+p.name+'.tmp')
 with t.open('xb') as f:f.write(data); f.flush();os.fsync(f.fileno())
 os.link(t,p);t.unlink()
 par=os.open(p.parent,os.O_DIRECTORY);os.fsync(par);os.close(par)
def emit(p,d):atomic(p,(json.dumps(d,sort_keys=True,allow_nan=False,indent=1)+'\n').encode())
def lockspace():
 N(shutil.disk_usage(D).free>512*(1<<20),'stable ext4 free space below 512MiB')
def setup():
 sys.path[:0]=[str(S),str(R)]
 import common as M
 spec,stem,path,dims,sc,fold=M.h600(R,M.load_protocol())
 N(len(stem)==len(set(stem))==600 and list(path)==stem,'exact standard H600 roster')
 N(all(p.is_file() for p in path.values()),'H600 image asset')
 return M,spec,stem,path,dims,sc
def data_guard():
 gate={'labels':False}; spec=rd(R/rd(S/'protocol.json')['spec'])
 gt=(R/spec['truth']['path']).resolve()
 def audit(event,args):
  if event in ('socket.connect','socket.getaddrinfo','subprocess.Popen','os.system','os.posix_spawn','os.exec'):
   raise PermissionError('no subprocess/network in exact H600 CPU path')
  if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
   q=Path(os.fsdecode(args[0]));t=str(q).lower()
   if 'test1000' in t or t.startswith(('/dev/nvidia','/dev/dri')):raise PermissionError('no GPU/Test1000')
   if not gate['labels'] and (q.resolve()==gt or 'labels' in [u.lower() for u in q.parts]):raise PermissionError('label boundary')
 sys.addaudithook(audit)
 try: open(gt).close()
 except PermissionError:pass
 else:raise RuntimeError('truth path audit guard misconfigured')
 return gate
def ingress(mode):
 data_guard()
 warnings.filterwarnings("ignore",message=r"Zero area box skipped:.*",module=r"ensemble_boxes.*")
 compat=R/'runs/research/dot62-h2x-p2-swapguard-20261221a/frozen-score-import-75d1gzbg/compat'
 sys.path.insert(0,str(compat))
 pin(R/'postproc_eval.py','cdb6f6eef11ee59e5a4c010347c018ad7e7bd2529c7c76c9a3803f559675d702')
 pin(R/'r38_r39_credit.py','d0c24ff909899d9775ebeca9fbf9be78eccb8383faf24cdc6415b416f82fe249')
 pin(R/'r9_cpu/d2_rt_duplicates_lib.py','57a903a5451e3ab2c4992ed86dc4ed98b4dfe59ee84e1b32a9da1ac82528c394')
 pin(compat/"ensemble_boxes/__init__.py","6cb3364fb190d25cb5a7669f4a0cc8862c9b4992384fe94ba6e64904ad3f3099")
 pin(compat/"ensemble_boxes/ensemble_boxes_wbf.py","967bc5d3b464aebba1624e60379035f48cd4eaab70681f3e8f02088837cfde47")
 import joblib
 import numpy as np
 from threadpoolctl import threadpool_limits
 M,spec,stems,_,dims,scene=setup()
 sys.path[:0]=[str(C),str(Q)]
 from score_s0_base import bound
 import s0_core as F
 import e6_mature_replay as LF
 import lb_frozen_mature_replay as BF
 import r15_score as P15
 from e05_competition_eval import Box,valid_box
 from r9_cpu.d2_rt_duplicates_lib import nms
 from research.r45_production import produce as P45
 from research.r44_production.common import cases,RECIPE
 from r24_data import prediction_bytes
 f=rd(P/'fusion.json');pp=rd(P/'package.json');z=rd(P/'backend-production-seal.json')
 N(f['source_count']==29 and f['total_weight']==52.5 and z['zip_sha256']==pp['zip_sha256']=='910342b2f89c8ca49691948aeb29b31a93bbb30032cde9df18384de6e2247e27' and f['head_sha']==HEAD,'#250 anchor')

 h=rd(L/'source/anchor-plan.json');reg=rd(pin(R/h['historical_directory']/'run/registry.json',h['historical_registry_sha256']))['P13+ECDet2']
 head=joblib.load(pin(R/reg['head']['path'],HEAD));N(head.n_features_in_==32 and reg['job']['version']=='V38' and not reg['job']['replace_c3'] and reg['job']['tau']==.001,'production head recipe')
 case=cases(P15.read(RECIPE))['V38'];N(list(case['additions'].items())==[('C3',4),('Best',4),('C4',4)] and case['method']=='TransferExpanded','exact ordered additions')
 inv=rd(C/'stream_inventory.json');refs=bound(spec,inv)['full']
 ww=[q['original_weight'] for q in inv['slots']]
 N(len(refs)==len(ww)==26 and ww+[2,2,2]==f['source_weights'] and sum(ww)==46.5,'26 slots and locked additions')
 base={}
 for slot,rec in refs.items():
  p=pin(R/rec['path'],rec['sha256'])
  if rec.get('selector'):
   x=P15.read(p)
   for k in rec['selector'].split('.'):x=x[k]
   src=x.items()
  else:src=F.stream_mapping(p)
  base[slot]=F.numeric_bank(src,stems)
  print('SOURCE',slot,rec['checkpoint'][:12],sum(map(len,base[slot].values())),flush=True)
 proxy=SimpleNamespace(stems=stems,nms=lambda rows,_:rows,take=lambda bank,**_:bank)
 ll,_=LF.bank(proxy)
 bb=BF.swb(proxy)
 gd=rd(G/'complete.json');N(gd['e2']==f['hard_checkpoint_sha256'] and gd['row_count']==600 and not gd['h600_labels_opened'],'Guided pinned endpoint')
 hard={};guide_pins=[]
 for x in gd['chunks']:
  q=rd(pin(G/x['receipt'],x['sha256']));p=pin(G/q['bank'],q['sha256']);guide_pins.append(q['sha256'])
  N(q['contract']['eval_images']=='1a6bf43a5483a918e96246600bc5beaadae40c9defa7779a2d517bf696ce7657' and q['contract']['e2']==gd['e2'],'Guided chunk scope')
  with gzip.open(p,'rt') as g:
   for line in g:
    j=json.loads(line);s=j['stem'];N(s not in hard,'Guided duplicate');one=j['arms']['hard'];N(all(x['row']=={y['cell']:y['row'] for y in one['raw']}[x['cell']] for x in one['native']),'Guided raw/native identity');hard[s]=[x['row'] for x in one['native']]
 hard=F.numeric_bank(hard.items(),stems)

 pin(R/'research/r45_production/produce.py','7791aa219410ca3376f980691deb0ec8fd76989f85327f5c60e846d42517002e')
 pin(R/'research/r44_production/fusion.py','9f5d9b0ba0b1bdf2b6e4c9e129459058d404b34868b79b964ef1eafbbbfa887b')
 pin(RECIPE,'1ff2d17fe83375dda9537e5ab0ff04571c7606a276e2c9e978fb26aaf0c21838')
 old=rd(pin(OLD/'s0-seal.json','1a7c3f6de9d7a7a8960611f291bb74758fd833f93d568f3b05723c7076e88d50'))
 N(old['source_bindings']=={str(k):v for k,v in refs.items()} and old['Guided']==guide_pins,'exact historical 29 H600 bindings')
 refp=pin(OLD/'s0-REF.json.gz',old['arms']['REF']); ref=gz(refp)
 N(list(ref)==stems and len(ll)==len(bb)==600 and set(ll)==set(bb)==set(stems),'REF and Swin exact roster')
 from donor import load
 c,ci=load('C',stems,dims,Box); tt,ti=load('T',stems,dims,Box)
 def boxes(rs):return [Box(int(q[0]),tuple(map(float,q[1:5])),float(q[5])) for q in rs]
 def shape(xs):return nms([q for q in xs if q.confidence>=.001],.7)
 def predict(stem,recipes):
  raw={k:boxes(v[stem]) for k,v in base.items()}
  prepared=[raw[k] if k<12 or k==15 else nms(raw[k],.7) for k in range(20)]
  native={'C3':{stem:raw[20]},'Best':{stem:raw[21]},'C4':{stem:raw[22]}}
  donors={n:{stem:v} for n,v in [('R45Final',raw[23]),('R45Best',raw[24]),('IRX-real',shape(raw[25])),('Swin-L',shape(boxes(ll[stem]))),('Swin-B',shape(bb[stem])),('Guided-hard',boxes(hard[stem])),('C',c[stem]),('T',tt[stem]),('Z',[])]}
  parts=[['R45Final',4],['R45Best',4],['IRX-real',2],['Swin-L',2],['Swin-B',2],['Guided-hard',2]]
  P45._S.update(native=native,ww=ww[:20],prepared={stem:prepared},r45=donors,jobs={})
  for a,extra in recipes.items():
   P45._S['jobs'][a]=(case,parts+[[k,2] for k in extra],.001,head)
   sid,rows=P45.predict((stem,a));N(sid==stem and len(rows)<=100 and all(map(valid_box,rows)),'production output')
   yield a,rows
 from r24_data import packed
 with threadpool_limits(limits=1):
  for i in (0,1,2,3,47,128,249,599):
   s=stems[i];z=dict(predict(s,{'REF':()}))['REF']
   N(json.dumps(packed({s:z})[s])==json.dumps(ref[s]),f'bit-exact historical REF {s}')
  n={'authorization':AUTH,'REF':sha(refp),'old_seal':sha(OLD/'s0-seal.json'),'head':HEAD,'donors':{'C':ci,'T':ti},'roster':spec['manifest'],'base_slots':29,'base_weight':52.5,'labels_read':False,'recipe':ARMS,'ref_witnesses':8,'source_sha256':sha(Path(__file__)),'donor_loader_sha256':sha(D/'donor.py')}
  if mode=='cold': print(json.dumps(n,sort_keys=True));return
  if mode=='prelabel':
   N(not (D/'input-seal.json').exists(),'concurrent/old inputs');emit(D/'input-seal.json',n)
   keys=('Z','T','C','CT')
  else:
   permit=rd(D/'conditional.json'); N(permit['input_seal_sha256']==sha(D/'input-seal.json') and rd(D/'input-seal.json')==json.loads(json.dumps(n)),'condition custody')
   y=rd(pin(D/'initial-result.json',permit['initial_result_sha256']))
   a={k:z['full_pct'][0] for k,z in y['arms'].items()}
   N(y['outcome']=='COMPLETE_EXACT_250_FIXED_E05_INITIAL' and a['CT']>max(a['REF'],a['C'],a['T']),'strict condition')
   N(permit['arm']==('ZT' if a['T']>=a['C'] else 'CZ'),'condition arm'); keys=(permit['arm'],)
  for a in keys:
   out={}
   for i,s in enumerate(stems):
    out[s]=dict(predict(s,{a:ARMS[a]}))[a]
    if (i+1)%150==0:print(a,i+1,flush=True)
   p=D/f's0-{a}.json.gz';atomic(p,prediction_bytes(out))
   emit(D/f's0-{a}.seal.json',{'arm':a,'bank_sha256':sha(p),'input_seal_sha256':sha(D/'input-seal.json'),'images':600,'labels_read':False,'slots':29+len(ARMS[a]),'weight':52.5+2*len(ARMS[a])})
if __name__=='__main__':
 import fcntl
 N(sys.argv[1] in ('cold','prelabel','conditional') and os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU-only')
 N(os.sched_getaffinity(0)=={6} and os.nice(0)>=19,'CPU6 nice19')
 with open(R/'runs/ops/cpu-sidecar-guard-20261217a/replay-heavy.lock','rb') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  lockspace();ingress(sys.argv[1])
