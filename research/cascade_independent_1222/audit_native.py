"""Read only 600 sealed candidate files/modern 27-stream same-target ledger (no rerun or fusion)."""
from pathlib import Path
import os,sys,json,gzip,hashlib,collections,numpy as np
ROOT=Path.home()/'projects/mmd';OUT=Path.home()/'.local/share/mmd-q-ssd-20261221/truncation-1222/cascade'; assert Path.cwd()==ROOT and os.environ.get('CUDA_VISIBLE_DEVICES')==''
sys.path[:0]=[str(ROOT/'runs/research/dot62-blank-search-20261221'),str(ROOT)]
from census import iou,xy
import e05_competition_eval as E
def sh(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p,d):
 assert sh(p)==d
 return json.loads(gzip.decompress(p.read_bytes()) if str(p).endswith('.gz') else p.read_bytes())
j=ROOT/'runs/ops/r18-jobs/r18-night-01/cascade-train/validation-epoch026'; pin='a76a587e4835723a5b49b527ba65d09e676bdbe2cb70a29da2fcf007d2724485';ck='7249e831df7f7ec6f7bed714cf7e3be0abae96d317967616ee4526255780147f'
rec=json.loads((j/'report.json').read_bytes());assert rec['images']==600 and rec['training_images']==1400 and rec['fusion_sha256']==pin and rec['checkpoint_sha256']==ck and not rec['preview']
modern=load(ROOT/'runs/research/dot62-blank-search-20261221/mature-ledger.json','e2a874cf29fcca6dacbf60ea5ababa9890f15ead22a408250c5a077abee897a6')
bank=load(j/'fusion-candidates.json.gz',pin)
v=ROOT/'runs/val/mmd-r22-claude';old=load(v/'predictions/V10.json.gz','4740185dd498b7d49db210f8f525d863cd9b6fdddc11183b4eb7ddeee1943e8e')
c26=load(v/'predictions/single_C26.json.gz','f42fb7b8bd043b3856d996df826f89011c8be80e964554ea443f36fd504cbbc4')
prior=json.loads((v/'cascade_coverage.json').read_bytes())
assert set(bank)==set(old)==set(c26)==set(rec['image_stems'])
g=collections.defaultdict(list)
for r in modern:g[r['s']].append(r)
assert len(modern)==4028
th=np.array(E.IOU_THRESHOLDS); tags={};stats={};groups=collections.defaultdict(set);cats=collections.defaultdict(collections.Counter)
def note(key,m,cs,ss):
 stats[key]=stats.get(key,0)+int(m.sum())
 if m.any():groups[key].add(ss)
 cats[key].update(cs[m].tolist())
def cov(rows,w,c):
 a=np.asarray(rows).reshape(-1,6); mat=iou(w,xy(a[:,1:5])) if len(a) else np.zeros((len(c),0));sel=mat*(c[:,None]==a[None,:,0]);return sel.max(1,initial=0),mat.max(1,initial=0)
for s,rs in g.items():
 t=xy(np.array([r['bbox'] for r in rs]));cs=np.array([E.CLASSES.index(r['c']) for r in rs]);sc=rs[0]['sc'];ref,_=cov(old[s],t,cs);oldc,_=cov(c26[s],t,cs)
 # Reconstruct official native TP assignment on the rows eligible after the original fusion-input cutoff; these aren't mature-pool TP.
 pred=E.top_predictions([E.Box(int(p[0]),tuple(p[1:5]),p[5]) for p in bank[s]])
 ap=np.asarray([[p.category,*p.xywh,p.confidence] for p in pred]).reshape(-1,6);single=np.zeros((len(t),len(th)),bool)
 for name,rows in [('eligible1k',bank[s]),('top100',ap)]:
  x,anyx=cov(rows,t,cs)
  for j0,vv in enumerate(th):
   if name=='top100':
    mm=iou(xy(ap[:,1:5]),t)
    for a,c in zip(mm,ap[:,0]):
     ok=(cs==int(c))&~single[:,j0]&(a>=vv)
     if ok.any():single[np.where(ok,a,-1).argmax(),j0]=True
   legacy=(oldc>=vv)&(ref<vv)
   note(f'{name}/{vv:.2f}/legacy',legacy,cs,sc)
   for pool in ['P2E2','P13E2']:
    an=np.array([r[pool]['any'] for r in rs]);sm=np.array([r[pool]['same'] for r in rs]);wins=np.array([bool(r[pool]['wins'][j0]) for r in rs])
    for desc,m in [('modern_anyclass_absent',an<vv),('modern_sameclass_absent',sm<vv),('modern_final_failed',~wins)]:
     k=f'{name}/{vv:.2f}/{pool}/{desc}'
     note(k+'/all',m,cs,sc);note(k+'/C26_correct_geometry',m&(x>=vv),cs,sc);note(k+'/legacy_overlap',m&legacy,cs,sc)
     if name=='top100':note(k+'/C26_singleTP',m&single[:,j0],cs,sc)
assert stats['top100/0.75/legacy']==prior['unique_vs_V10_fused']['single_C26']['0.75']['only_a']==110
out=dict(old110_reproduced=True,scenes=len(set(r['sc'] for r in modern)),gt=len(modern),native_sha=pin,ledger=sh(ROOT/'runs/research/dot62-blank-search-20261221/mature-ledger.json'),source=sh(Path(__file__)),legacy_epochs=26,
counts=stats,classes=dict(cats),scene_counts={k:len(v) for k,v in groups.items()},no_new_inference=True,no_fusion=True)
with (OUT/'support.json').open('x') as f:json.dump(out,f,indent=1,sort_keys=True)
