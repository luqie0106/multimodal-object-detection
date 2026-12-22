"""Independently read H600 emitted rows and winners, no R5, inference or fusion."""
from pathlib import Path
import sys,os,hashlib,json,gzip
from collections import defaultdict,Counter
import numpy as np
R=Path.home()/'projects/mmd';F=Path.home()/'.local/share/mmd-q-ssd-20261221/truncation-1222/cascade/mature'
assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and Path.cwd()==R
sys.path.insert(0,str(R));import e05_competition_eval as E
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
c=json.loads((F/'complete.json').read_bytes());z=json.loads((F/'before-labels.json').read_bytes());assert c['seal']==sha(F/'before-labels.json')
p=R/'runs/research/dot62-blank-search-20261221/mature-ledger.json';assert sha(p)=='e2a874cf29fcca6dacbf60ea5ababa9890f15ead22a408250c5a077abee897a6';old=json.loads(p.read_bytes());gt=defaultdict(list);nidx={}
for a in old:
 assert a['i']==len(gt[a['s']]);gt[a['s']].append(E.Box(E.CLASSES.index(a['c']),tuple(a['bbox'])))
cc=R/'runs/ops/r18-jobs/r18-night-01/cascade-train/validation-epoch026/fusion-candidates.json.gz';assert sha(cc)==z['pin']
nc={s:[E.Box(int(q[0]),tuple(q[1:5]),q[5]) for q in v] for s,v in json.loads(gzip.decompress(cc.read_bytes())).items()};sf=np.array([max((E.iou(b.xyxy,q.xyxy) for b in nc[a['s']] if b.category==q.category),default=0.) for a in old for q in [gt[a['s']][a['i']]]]);res={};hh={};rs={}
for pool in ('P2E2','P13E2'):
 p=F/(pool+'-noGT.json.gz');assert sha(p)==z['hashes'][pool]
 bank={s:[E.Box(int(q[0]),tuple(q[1:5]),q[5]) for q in v] for s,v in json.loads(gzip.decompress(p.read_bytes())).items()};assert set(bank)==set(gt) and len(bank)==600
 sc=E.score_competition(gt,bank);ref=c['results'][pool]['A']['append_pct'][0];assert abs(sc['mAP50-95']*100-ref)<1e-9
 p=F/(pool+'-scores.npz');hh[pool]=sha(p)
 with np.load(p,allow_pickle=False) as hw:
  assert hw['stems'].tolist()==list(gt);win=hw['winners']>=0
 base=np.array([a[pool]['wins'] for a in old],bool);gm=np.array([a[pool]['any'] for a in old])
 dif=(sf[:,None]>=np.array(E.IOU_THRESHOLDS))&(gm[:,None]<np.array(E.IOU_THRESHOLDS))&win&~base;rs[pool]=dif
 assert ((win)&~base).sum(0).tolist()==c['results'][pool]['A']['gained'];assert ((~win)&base).sum(0).tolist()==c['results'][pool]['A']['lost']
 res[pool]=sc['mAP50-95']*100
j=rs['P2E2']&rs['P13E2'];bys=[Counter(a['c'] for i,a in enumerate(old) if j[i,k]) for k in range(10)]
out=dict(official_row_recount=res,score_array_sha=hh,dual_common_strict_native_converted=j.sum(0).tolist(),common_classes=bys,source=sha(Path(__file__)))
with (F/'independent.json').open('x') as f:json.dump(out,f,indent=1)
