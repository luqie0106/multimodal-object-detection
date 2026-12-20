"""Read-only: reconcile trace rows against original official WBF final S0 winners; never run fusion or rerank."""
import collections,gzip,hashlib,json,statistics,struct,sys
from pathlib import Path
import numpy as np
X=Path('runs/research')
A=X/'astra-fusion-round3-a-20261219a-r1'
Y=X/'astra-r7-yolo26m-paired-e20-e40-mature-a-s0-20261220a'
H=X/'astra-yolo-highrank-A-first-loss-20261220a/trace-r5'
def pin(p,h):
 b=p.read_bytes();assert hashlib.sha256(b).hexdigest()==h,p;return b
def js(p,h):return json.loads(pin(p,h))
def gz(p,h):return json.loads(gzip.decompress(pin(p,h)))
r=js(H/'complete.json','20e69a763c9af4693ecd322a2981ad69421148cb340c1955e18565b5ad20f605')
j=js(H/'replay-exact-before-labels.json','ae351cf852c86484d82787b092ce29a809e322871c03f5e64f9b0451a1af24a7')
m=js(Y/'complete.json','2b84877d66ce9fddad03d6746a4c68294ba30cab93a6c5ff5cacf8aa996cf311')
assert j['only_unchanged_scores'] and j['view']=='native original Top300 .001'
assert r['outcome']=='EXACT_TOP300_MATURE_A_STAGED_LOSS_READ_ONLY' and r['no_production_no_gpu']
assert {tuple(q) for q in j['exact_pairs']}=={(q['pool'],q['arm'],q['stem']) for q in r['GTs']}
assert {k:v for k,v in r['inputs'].items() if not k.endswith('/truth.json.gz')}==j['assets']
g=gz(Path('runs/val/mmd-r9b/joint-v1/truth.json.gz'),'3594c504c0e639baf0ffa68aa3a1f0462392aa50733d4341759e8c129a2cc42d')['truth']
def load(p,k):
 n=f'{p}-{k}.npz'; pin(Y/n,m['paired_assets'][n])
 with np.load(Y/n,allow_pickle=False) as d:
  s=d['stems'].tolist();a=d['winners'][:,5]
  assert len(s)==len(set(s))==600 and a.shape==(4028,)
  return s,a
def pack(r):return struct.pack('>B5d',int(r[0]),*r[1:])
def iou(a,b):
 def xy(z):return z[1]-z[3]/2,z[2]-z[4]/2,z[1]+z[3]/2,z[2]+z[4]/2
 x=xy(a);y=xy(b)
 q=max(0.,min(x[2],y[2])-max(x[0],y[0]))*max(0.,min(x[3],y[3])-max(x[1],y[1]))
 u=(x[2]-x[0])*(x[3]-x[1])+(y[2]-y[0])*(y[3]-y[1])-q
 return q/u if u>0 else 0.
stages=['WBF_GEOMETRY_OR_CLUSTER_NO_QUALIFYING_ROW','WBF_KEEP_PRE200_DEDUP_OR_PRE_CUTOFF','UNOBSERVABLE_REALCREDIT_GEOMETRY_CONTRADICTION','NMS90_GEOMETRY_STILL_VALID_BEFORE_SUPPRESSION','CONFIDENCE_FLOOR_AFTER_REALCREDIT_NMS','TOP100_RANK_NO_SEAT_GEOMETRY_STILL_VALID']
base_counts={}
kinds={}
for p in 'P13E2','P2E2':
 s,a=load(p,'A');axis=[(k,t) for k in s for t in range(len(g[k]))]
 idx={k:i for i,k in enumerate(axis)}
 ag=A/f'{p}-noGT.json.gz';ga=gz(ag,j['assets'][str(ag)])
 for k in 'stock_e40','p2_e40':
  ss,b=load(p,k);assert s==ss
  data=[q for q in r['GTs'] if (q['pool'],q['arm'])==(p,k)]
  tg=Y/f'{p}-{k}-noGT.json.gz';tr=gz(tg,j['assets'][str(tg)])
  losses={axis[i] for i in np.flatnonzero((a>=0)&(b<0))}
  assert {(q['stem'],q['gt_index']) for q in data}==losses
  for q in data:
   si,gi=q['stem'],q['gt_index']; pos=idx[si,gi];oi=int(a[pos]);rr=ga[si][oi]
   assert pack(rr)==pack(q['old_box']['row'])
   assert q['gt']==g[si][gi][:5]
   assert 1+sorted(range(len(ga[si])),key=lambda i:-ga[si][i][-1]).index(oi)==q['old_rank']
   assert abs(q['old_iou']-iou(rr,q['gt']))<1e-12
   # Independently check the final state with its archived output, not observer score.
   mm=max([iou(v,q['gt']) for v in tr[si] if v[0]==q['gt'][0]] or [0])
   assert abs(mm-q['stages'][-1]['max_same_class_iou'])<1e-12 and mm<.75
   for ss0 in q['stages']:
    best=ss0['best']
    if best:
     assert best['row'][0]==q['gt'][0] and abs(iou(best['row'],q['gt'])-ss0['max_same_class_iou'])<1e-12
    for v in ss0['qualifying']:
     assert v['row'][0]==q['gt'][0] and abs(iou(v['row'],q['gt'])-v['iou'])<1e-12 and v['iou']>=.75
    assert bool(ss0['same_class_qualifying'])==(ss0['max_same_class_iou']>=.75)
   yes=[z['max_same_class_iou']>=.75 for z in q['stages']]
   assert sorted(yes,reverse=True)==yes and stages[yes.index(False)]==q['first_loss']
   for e in q['suppression']:
    if e['suppressing'] is not None:
     v=e['suppressing'];assert abs(iou(e['lost']['row'],v['row'])-v['pair_iou'])<1e-12 and v['pair_iou']>.90
  cc=collections.Counter(q['first_loss'] for q in data)
  assert dict(cc)==r['summary'][f'{p}/{k}/all']['category_counts']
  hc=collections.Counter(q['first_loss'] for q in data if q['old_rank']<=12)
  assert dict(hc)==r['summary'][f'{p}/{k}/rank_le_12']['category_counts']
  base_counts[f'{p}/{k}']={'loss_count':len(losses),'original_rank_median':statistics.median(q['old_rank'] for q in data),'highrank':sum(hc.values())}
  kinds[f'{p}/{k}']=dict(cc)
print(json.dumps(dict(outcome='INDEPENDENT_E05_WINNER_AXIS_AND_ARCHIVED_FINAL_ROW_PARITY',replay_image_recipe_pairs=len(j['exact_pairs']),events=len(r['GTs']),old_winner_rows_bitwise_equal=len(r['GTs']),final_same_class_iou_recomputed=len(r['GTs']),stage_categories_validated=kinds,official_baseline_counts=base_counts),indent=2))
