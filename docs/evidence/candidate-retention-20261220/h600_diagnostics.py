"""Read-only Guided #248 candidate lifecycle with official already-produced H600 ledgers."""
import collections as co,gzip,hashlib,json,math,os,sys
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
R=Path.home()/'projects/mmd'; X=R/'runs/research'
GPU=X/'astra-r7-guided-c2-paired-20261220a-temp-off-r2'; D=X/'astra-r7-guided-c2-cpu-score-20261220a'
A=X/'astra-fusion-round3-a-20261219a-r1'
PIN={'terminal':'eb94212b0d8dae847344d03a653060514742b53f7810834375c3414d16e8e92e',
     'export':'bbb3684dcb6d4e069c5a7ea4928e5b167baffeabfa44191a39e4135e8c861c7a',
     'complete':'f7f81f8c4347ff146ce76b921b6ae8a7ff23ee55ab817ca615f5c8cd38bb929c',
     'seal':'02c3401038a160ebfc5a0d00290d9165419dd41b5f3a0082f77a4528b77720cc',
     'truth':'3594c504c0e639baf0ffa68aa3a1f0462392aa50733d4341759e8c129a2cc42d'}
assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0)=={7}
sys.path.insert(0,str(R))
import e05_competition_eval as E
TH=np.array(E.IOU_THRESHOLDS)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def pin(p,h):assert p.is_file() and sha(p)==h,p;return p
def get(p):return json.loads(p.read_bytes())
def gz(p):
 with gzip.open(p,'rt') as f:return json.load(f)
def tr(r):
 a=np.asarray(r,np.float64).reshape(-1,6);c=a[:,0];x=a[:,1:3];w=a[:,3:5]/2
 return c,np.column_stack((x-w,x+w))
def overlaps(gt,pr):
 a,g=tr(gt);b,p=tr(pr)
 z=(np.minimum(g[:,None,2:],p[:,2:])-np.maximum(g[:,None,:2],p[:,:2])).clip(0).prod(2)
 u=(g[:,2:]-g[:,:2]).prod(1)[:,None]+(p[:,2:]-p[:,:2]).prod(1)-z
 return np.where(a[:,None]==b,z/u.clip(1e-12),-1.)
def best(g):
 a=g.argmax(1) if g.shape[1] else np.full(g.shape[0],-1)
 return a,np.array([max(0.,g[k,i]) if i>=0 else 0. for k,i in enumerate(a)])
def maxcard(g,th):
 if not g.size:return 0
 return int((maximum_bipartite_matching(csr_matrix(g>=th),perm_type='column')>=0).sum())
def native_top(x):
 a=[E.Box(r[0],tuple(r[1:5]),r[-1]) for _,r in x]
 lookup={id(b):i for i,b in enumerate(a)}
 return [x[lookup[id(b)]] for b in E.top_predictions(a)]
def plain(r):return r[1] if len(r)==2 else r
def reduce(m,seq):
 ids,vals=best(m)
 def one(j,v):
  if j<0 or v<=0:return None
  r=seq[j]; p=plain(r)
  return dict(row=int(j),cell=(r[0] if len(r)==2 else None),iou=float(v),score=p[-1])
 return vals,[one(j,v) for j,v in zip(ids,vals)]
def main():
 pin(GPU/'gpu-terminal.json',PIN['terminal'])
 a=get(pin(D/'complete.json',PIN['complete']));b=get(pin(D/'before-labels.json',PIN['seal']))
 t=gz(pin(R/'runs/val/mmd-r9b/joint-v1/truth.json.gz',PIN['truth']))['truth']
 e=get(pin(GPU/'candidate-export/complete.json',PIN['export']))
 pair={};parts={}
 for n,h in a['paired_assets'].items():
  with np.load(pin(D/n,h),allow_pickle=False) as f:
   pair[n[:-4]]=f['winners'].copy()
   order=f['stems'].tolist()
   if 'stems' not in locals():stems=order
   else:assert stems==order
 for p,h in a['A_parent'].items():
  parts[p+'-A']=gz(pin(A/f'{p}-noGT.json.gz',h))
  for arm in ('hard','generic'):
   k=p+'-'+arm;fn=k+'-noGT.json.gz';parts[k]=gz(pin(D/fn,b['assets'][fn]))
 c=co.Counter();idx=0; led=[]; seen=set(); input_counts=co.Counter(); spatial_max=0
 for doc in e['chunks']:
  j=get(pin(GPU/'candidate-export'/doc['receipt'],doc['sha256']))
  with gzip.open(pin(GPU/'candidate-export'/j['bank'],j['sha256']),'rt') as f:
   for im in map(json.loads,f):
    s=im['stem']; assert s not in seen; seen.add(s)
    truth=t[s];n=len(truth);spatial_max=max(spatial_max,n)
    bank={}
    for a1 in ('generic','hard'):
     for k in ('raw','native'):
      v=[(x['cell'],x['row']) for x in im['arms'][a1][k]]
      bank[(a1,k)]=v
      for _,r in v:input_counts[(a1,k,r[0])]+=1
     bank[(a1,'top100')]=native_top(bank[(a1,'native')])
    add={k:v[s] for k,v in parts.items()}
    assert s in t
    if not n:continue
    # The candidate exports and official ledger have intentionally different order.
    if 'base_idx' not in locals():
     base_idx={};off=0
     for k in stems:base_idx[k]=off;off+=len(t[k])
     assert off==4028
    ix=base_idx[s];mm={k:overlaps(truth,[plain(x) for x in v]) for k,v in bank.items()}
    mm.update({k:overlaps(truth,v) for k,v in add.items()})
    bests={k:reduce(mat,bank[k] if k in bank else add[k]) for k,mat in mm.items()}
    ww={k:x[ix:ix+n] for k,x in pair.items()}
    for g1 in ('hard','generic'):
     for z,th in enumerate(TH):
      for stage in ('raw','native','top100'):
       key=(g1,stage);maxs=bests[key][0]
       c[(g1,stage,'geometric_gt',z)]+=int((maxs>=th).sum())
       q=maxcard(mm[key],th);c[(g1,stage,'joint_gt_bound',z)]+=q
       if stage=='top100':
        p1=ww['single-'+g1][:,z]>=0
        c[(g1,stage,'official_match',z)]+=int(p1.sum())
        assert q>=int(p1.sum()) and not (p1&(maxs<th-1e-12)).any()
      rc=bests[(g1,'raw')][0]>=th;nc=bests[(g1,'native')][0]>=th;tc=bests[(g1,'top100')][0]>=th
      c[(g1,'raw_to_native','lost_geo',z)]+=int((rc&~nc).sum())
      c[(g1,'native_to_top100','lost_geo',z)]+=int((nc&~tc).sum())
    for p in ('P13E2','P2E2'):
     for a1 in ('A','generic','hard'):
      k=p+'-'+a1
      for zi,th in enumerate(TH):
       cover=bests[k][0]>=th;win=ww[k][:,zi]>=0;q=maxcard(mm[k],th)
       c[(p,a1,'geometric_gt',zi)]+=int(cover.sum())
       c[(p,a1,'joint_gt_bound',zi)]+=q
       c[(p,a1,'official_match',zi)]+=int(win.sum())
       assert q>=int(win.sum()) and not (win&(bests[k][0]<th-1e-12)).any()
     for a1,b1 in (('hard','A'),('generic','A'),('hard','generic')):
      aa=ww[p+'-'+a1]>=0;bb=ww[p+'-'+b1]>=0
      for zz in range(10):
       c[(p,a1+'-vs-'+b1,'gains',zz)]+=int((aa[:,zz]&~bb[:,zz]).sum())
       c[(p,a1+'-vs-'+b1,'losses',zz)]+=int((bb[:,zz]&~aa[:,zz]).sum())
       c[(p,a1+'-vs-'+b1,'optimistic_union_count',zz)]+=int((aa[:,zz]|bb[:,zz]).sum())
    for pos,gt in enumerate(truth):
     q={'image':s,'id':im['id'],'gt_ordinal':pos,'global_ledger_index':ix+pos,'category':int(gt[0]),'gt_xywh':gt[1:5],
        'max_same_class':{('::'.join(k) if isinstance(k,tuple) else k):v[1][pos] for k,v in bests.items()},
        'official_winner':{}}
     for k,v in ww.items():
      bankseq=bank[(k.removeprefix('single-'),'top100')] if k.startswith('single-') else add[k]
      a1={}
      for w,jj in enumerate(v[pos]):
       if jj<0:continue
       row=bankseq[jj];x=plain(row)
       a1[str(w)]={'row':int(jj),'cell':row[0] if len(row)==2 else None,'score':x[-1],'iou':E.iou(E.Box(int(gt[0]),tuple(gt[1:5])).xyxy,E.Box(x[0],tuple(x[1:5])).xyxy)}
      q['official_winner'][k]=a1
     led.append(q)
 assert len(seen)==600 and len(led)==4028 and sorted(q['global_ledger_index'] for q in led)==list(range(4028))
 s=dict(scope='H600 held-out, GT offline only. Original #248 on frozen round3 A, separate from true #157, no full backend.',format='stage category/arm, metric, IoU index (0=50,9=95). For GT winners rows indexed zero-based in parent official physical order.',
     pins={**PIN,'A_parent':a['A_parent'],'paired':a['paired_assets'],'label_free_banks':b['assets']},max_gt_per_image=spatial_max,total_gt=len(led),
     source_class_counts=[[list(k),v] for k,v in sorted(input_counts.items())],counts=[[list(k),v] for k,v in sorted(c.items())],ledger=sorted(led,key=lambda x:x['global_ledger_index']))
 sys.stdout.buffer.write(gzip.compress(json.dumps(s,allow_nan=False,separators=(',',':')).encode(),mtime=0))
if __name__=='__main__':main()
