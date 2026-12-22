"""Fixed read-only support accounting. No relabeling, prediction, AP, or matching replay."""
import collections,gzip,hashlib,json,os,resource,sys,time
from pathlib import Path
import numpy as np
H=Path.home();R=H/'projects/mmd';V=H/'.local/share/mmd-q-ssd-20261221';D=V/'astra-low-position-class-1222';X=R/'runs/research'
REG=V/'codex-new-boxes-1222/out/regions';A=X/'astra-mask-vanilla-extend-prep-20261221a/E5/score'
C=("person","boat","animal","seat","sign","bicycle","car","ball","light","garbage can","uav","tricycle")
P=('P2E2','P13E2');T=(.5,.75);FLOOR=.001;LOCAL=.75
PINS={
 'Afit':(X/'c3r-20261214a/A.json','69f8802e854f4fb58b7cc062e6b04bbb57aa93d2f27dcb5d9896e55c9f661665'),
 'B':(X/'c3r-20261214a/B.json','3a5e334c61ebf374c2dd00e3213503171b71564f71c5ac66ea538074ce12a34a'),
 'scenes':(R/'runs/val/mmd-r4a-scene-reviewed.json','2f81b0167c74afae5fb2ae193dafdd32b49ffa26d9dcd754158fdb5207e9deb2'),
 'B-F':(X/'r19-lf-e0-20261215a/inputs/B.json','75abddeb667e48ec0f2065b59aae091b17f530c2e5cbe535092d7d3c433f0ddc'),
 'B-R':(X/'r20-lgf-20261215a/R/B.json.gz','a302bed6aabf1ddbc8f37e049430acd7bcfe398435ab6129f07fc2177f4c84c7'),
 'B-D':(X/'r20-lgf-20261215a/D/B.json.gz','51e15e9dd2259de5e5b1b3ad8bacc86d9e7fd43e44a0dd38436a89a252db9cb0'),
 'H-ledger':(X/'dot62-blank-search-20261221/mature-ledger.json','e2a874cf29fcca6dacbf60ea5ababa9890f15ead22a408250c5a077abee897a6'),
 'H-native':(REG/'sealed.json','c7197fdc1336894772a3b76c197e8a7978b930585bf9ebfff6acd3830df00083'),
 'H-before-labels':(REG/'pool/before-labels.json','6e5f3c9d11ef1af10da043649c2ab536d56781dbefe4bdc839a6d4d57e246e2e'),
 'H-A-complete':(A/'complete.json','8cd481f4a07675bf99f5c0db1fdd7b9a0b395f703399373530aaef91c9b612cd'),
 'H-P2E2-A':(A/'P2E2-A.npz','70f5fd7e3e2ee3f945e07c3f992eecea139a52952e9fbd6ed7b4a9f99fda9c09'),
 'H-P13E2-A':(A/'P13E2-A.npz','e56725cddbefb383cd0a35b4f0653ce3221f15d0fc83b27831c05b8f25309ee8'),
}
for p,k,s in [
 ('P2E2','CT','3c0ffad8d45e7c26eefae02327f007a200a240baa4702f7ab643763ec221c5b1'),
 ('P2E2','CS','f96a5bb164844678cfb3526067d57cc8d38205be984d02b8c9d24e5586d7c5e0'),
 ('P2E2','F','b4390399f3c0f3ca5e1c1ce05f2ed21ee6d080104c4f8802692682e45e95de64'),
 ('P13E2','CT','0d11cec9d9341ebe863d0a4eb39862d7293e5462c93282970a6f0d2fb1c4f448'),
 ('P13E2','CS','dd25717d78296c798e89ac770e3af952b3f270489f61eade0455f8bda0cdf86c'),
 ('P13E2','F','9623f3a0d62f7ac7f9ab72d9a3b11482610e9f803c0a052bfc4c3f28ed137f4e')]:
 PINS[f'H-{p}-{k}']=(REG/'pool'/f'{p}-{k}.npz',s)
assert sys.executable.endswith('/envs/fusion/bin/python') and os.environ['CUDA_VISIBLE_DEVICES']=='' and os.sched_getaffinity(0)=={2}
def sha(b): return hashlib.sha256(b).hexdigest()
def pin(p,h):
 b=p.read_bytes();assert sha(b)==h,(str(p),sha(b));return b
def load(k):
 p,h=PINS[k];b=pin(p,h);return json.loads(gzip.decompress(b) if p.suffix=='.gz' else b)
def extent(a): return np.c_[a[:,:2]-a[:,2:]/2,a[:,:2]+a[:,2:]/2]
def overlap(t,p):
 a=np.maximum(np.minimum(t[:,None,2:],p[None,:,2:])-np.maximum(t[:,None,:2],p[None,:,:2]),0).prod(2)
 b=(t[:,2:]-t[:,:2]).prod(1)[:,None]+(p[:,2:]-p[:,:2]).prod(1)-a
 return np.divide(a,b,where=b>0,out=np.zeros_like(a))
def box(rows):
 z=np.asarray(rows,dtype=np.float64).reshape(-1,6)
 assert np.isfinite(z).all()
 return z[(z[:,3:5]>0).all(1)]
def count(m,cat,scene,novel=None):
 z=np.flatnonzero(m);classes=collections.Counter(str(cat[i]) for i in z);sc=collections.Counter(scene[i] for i in z)
 return {'n':len(z),'scenes':len(sc),'largest_scene':max(sc.values(),default=0),'classes':classes,
 **({'new145':int(np.count_nonzero(m&novel))} if novel is not None else {})}
def fit_view(sc):
 a=load('Afit');b=load('B');sst=lambda d:Path(d['file_name']).stem
 sale={sc[sst(r)] for r in a['images']};sbl={sc[sst(r)] for r in b['images']}
 assert len(a['images'])==len(b['images'])==700 and not sale&sbl
 assert tuple(o['name'] for o in b['categories'])==C
 banks={k:load('B-'+k) for k in 'FRD'};banks['F']=banks['F']['rows']
 assert all(set(z)=={sst(r) for r in b['images']} for z in banks.values())
 gt=collections.defaultdict(list)
 for r in b['annotations']:
  if not r['iscrowd']:gt[r['image_id']].append(r)
 cat=[];scene=[];events={v:collections.defaultdict(list) for v in T}
 for im in b['images']:
  s=sst(im);g=gt[im['id']]
  if not g:continue
  tar=np.asarray([r['bbox'] for r in g]);tar[:,2:]+=tar[:,:2]
  tar=tar/np.asarray([im['width'],im['height']]*2)
  cl=np.asarray([r['category_id'] for r in g]);cat.extend(cl);scene.extend([sc[s]]*len(cl))
  assert ((0<=cl)&(cl<12)).all()
  raw={k:box(z[s]) for k,z in banks.items()};bounds={k:extent(z[:,1:5]) for k,z in raw.items()}
  ious={k:overlap(tar,bounds[k]) for k in raw}
  eq={k:np.equal.outer(cl,z[:,0]) for k,z in raw.items()}
  eligible={k:(z[:,5]>=FLOOR) for k,z in raw.items()};top={}
  for k,z in raw.items():
   q=np.flatnonzero(eligible[k]);q=q[np.argsort(-z[q,5],kind='stable')[:100]]
   top[k]=np.isin(np.arange(len(z)),q)
  for tau,ev in events.items():
   hit={k:ious[k]>=tau for k in raw}
   anyraw=np.logical_or.reduce([x.any(1) for x in hit.values()])
   anyel=np.logical_or.reduce([(hit[k]&eligible[k]).any(1) for k in raw])
   sameraw=np.logical_or.reduce([(hit[k]&eq[k]).any(1) for k in raw])
   sameel=np.logical_or.reduce([(hit[k]&eq[k]&eligible[k]).any(1) for k in raw])
   sametop=np.logical_or.reduce([(hit[k]&eq[k]&top[k]).any(1) for k in raw])
   aa=[~anyraw,anyraw&~anyel,anyel&~sameel&~sameraw,anyel&~sameel&sameraw,sameel&~sametop,sametop]
   assert (np.sum(aa,axis=0)==1).all()
   for name,m in zip(('no_any_raw_geometry','any_only_below_floor','wrong_only_no_raw_correct','wrong_eligible_raw_correct_below_floor','correct_eligible_only_outside_family_top100','correct_in_some_family_top100'),aa):
    ev[name].extend(m)
   sel=(hit['F']&eligible['F']).any(1)&~(hit['F']&eligible['F']&eq['F']).any(1)
   ev['F_geometry_but_no_F_eligible_correct'].extend(sel)
   relay=np.zeros(len(g),bool);relbelow=np.zeros(len(g),bool);relwrong=np.zeros(len(g),bool);relbelowraw=np.zeros(len(g),bool)
   for i in np.flatnonzero(sel):
    ids=np.flatnonzero(hit['F'][i]&eligible['F'])
    for k in 'RD':
     ok=(overlap(bounds['F'][ids],bounds[k])>=LOCAL).any(0)
     relay[i]|=bool((ok&eq[k][i]&eligible[k]).any())
     relbelow[i]|=bool((ok&eq[k][i]&~hit[k][i]&eligible[k]).any())
     relbelowraw[i]|=bool((ok&eq[k][i]&~hit[k][i]).any())
     relwrong[i]|=bool((ok&~eq[k][i]&eligible[k]).any())
   for n,m in [('aligned_correct_peer',relay),('aligned_correct_peer_but_no_correct_el_in_any_family',relay&~sameel),
               ('aligned_correct_below_target_peer',relbelow),
               ('nonredundant_aligned_eligible_peer_oracle',relbelow&~sameel),
               ('nonredundant_aligned_raw_peer_oracle',relbelowraw&~sameel),
               ('nonredundant_has_competing_aligned_wrong_peer',relbelow&~sameel&relwrong),
               ('relay_but_eligible_correct_already_elsewhere',relay&sameel)]:
    ev[n].extend(m)
 assert len(cat)==5296
 return {'gt':len(cat),'scenes':len(set(scene)),'stats':{str(t):{k:count(m,cat,scene) for k,m in v.items()} for t,v in events.items()}}
def final_view(sc):
 rows=load('H-ledger');ims=collections.defaultdict(list);native=load('H-native');pre=load('H-before-labels')
 assert len(rows)==4028 and native['labels_read'] is pre['labels_read'] is False
 for i,r in enumerate(rows):
  assert r['i']==len(ims[r['s']]) and r['sc']==sc[r['s']];ims[r['s']].append(i)
 w={}
 original_A=load('H-A-complete')
 from io import BytesIO
 for p in P:
  for k in ('A','F','CT','CS'):
   with np.load(BytesIO(pin(*PINS[f'H-{p}-{k}'])),allow_pickle=False) as z:
    assert z['stems'].tolist()==list(ims) and z['winners'].shape==(4028,10)
    if k=='A':assert original_A['arrays'][p+'-A.npz']==PINS[f'H-{p}-A'][1]
    else:assert z['original_e05_verified']
    w[p,k]=z['winners'][:,[0,5]]>=0
  assert (w[p,'A']==np.array([r[p]['wins'] for r in rows])[:,[0,5]]).all()
 banks={}
 for k in ('F','CT','CS'):
  src=REG/(k+'.json.gz');sig=native['arms'][k]
  bank=json.loads(gzip.decompress(pin(src,sig['sha256'])))
  assert sum(map(len,bank.values()))==sig['rows'] and set(bank)==set(ims)
  banks[k]=bank
 cat=np.array([C.index(r['c']) for r in rows]);scene=np.array([r['sc'] for r in rows])
 fit=load('Afit');B=load('B')
 seen={sc[Path(r['file_name']).stem] for obj in (fit,B) for r in obj['images']}
 new=np.array([r['sc'] not in seen for r in rows]);assert len(ims)==600 and len({r['s'] for i,r in enumerate(rows) if new[i]})<=145
 roster_new=sum(sc[s] not in seen for s in ims);assert roster_new==145
 HN={k:np.zeros((4028,2),bool) for k in banks}
 for s,ids in ims.items():
  trg=extent(np.array([rows[i]['bbox'] for i in ids]))
  for k,z in banks.items():
   q=box(z[s]);u=overlap(trg,extent(q[:,1:5]))
   HN[k][ids]=((u[:,:,None]>=np.asarray(T)) & np.equal.outer(cat[ids],q[:,0])[:,:,None]).any(1)
 amounts={}
 for ix,t in enumerate(T):
  olda={p:np.array([r[p]['any']>=t for r in rows]) for p in P}
  olds={p:np.array([r[p]['same']>=t for r in rows]) for p in P}
  a=olda[P[0]]|olda[P[1]];s=olds[P[0]]|olds[P[1]]
  pend=~(w[P[0],'A'][:,ix]|w[P[1],'A'][:,ix])
  cel={'both_A_miss_all':pend,'both_A_miss_no_old_any':pend&~a,'both_A_miss_old_wrong_only':pend&a&~s,'both_A_miss_old_has_correct':pend&s}
  assert np.equal(sum(cel[n] for n in list(cel)[1:]),pend).all()
  out={}
  for name,m in cel.items():
   counts={'cohort':m};h={k:v[:,ix] for k,v in HN.items()}
   for k,b in h.items():counts['native_'+k]=m&b
   for k in ('F','CS'):
    counts['native_CT_gain_vs_'+k]=m&h['CT']&~h[k]
    counts['native_CT_loss_vs_'+k]=m&h[k]&~h['CT']
   for p in P:
    for k in ('A','F','CS'):
     z=w[p,k][:,ix];y=w[p,'CT'][:,ix]
     counts[p+'_CT_actual_gain_vs_'+k]=m&y&~z
     counts[p+'_CT_actual_loss_vs_'+k]=m&z&~y
     counts[p+'_CT_native_and_actual_gain_vs_'+k]=m&h['CT']&y&~z
    counts[p+'_F_actual_gain_vs_A']=m&w[p,'F'][:,ix]
    counts[p+'_CS_actual_gain_vs_A']=m&w[p,'CS'][:,ix]
   bothct=w[P[0],'CT'][:,ix]&w[P[1],'CT'][:,ix]
   counts['both_CT_actual_new_vs_A']=m&bothct
   counts['both_CT_actual_with_CT_native_and_both_F_fail']=m&bothct&h['CT']&~(w[P[0],'F'][:,ix]|w[P[1],'F'][:,ix])
   counts['both_CT_actual_with_CT_native_and_both_F_CS_fail']=counts['both_CT_actual_with_CT_native_and_both_F_fail']&~(w[P[0],'CS'][:,ix]|w[P[1],'CS'][:,ix])
   out[name]={k:count(v,cat,scene,new) for k,v in counts.items()}
  pairs={}
  for p in P:
   y=w[p,'CT'][:,ix]
   for k in ('A','F','CS'):
    z=w[p,k][:,ix]
    pairs[p+'_CT_vs_'+k]={'gained':count(y&~z,cat,scene,new),'lost':count(z&~y,cat,scene,new)}
  amounts[str(t)]={'cohorts':out,'all_actual_old_loss_counts':pairs,'inputs_disagree_any':int((olda[P[0]]!=olda[P[1]]).sum()),'inputs_disagree_same':int((olds[P[0]]!=olds[P[1]]).sum())}
 return {'gt':len(rows),'images':len(ims),'new145_images':roster_new,'stats':amounts,'h600_source_native_keys':['F','CT','CS']}
def main():
 t=time.monotonic();cpu=time.process_time();sc=load('scenes')['scene_groups']
 b=fit_view(sc);h=final_view(sc)
 r={'method':'Coverage and previously sealed winners, no predicted relabeling; all relay is GT-assisted opportunity only. B700 OOF separate from H600.', 'source':sha(Path(__file__).read_bytes()),'pins':{k:v[1] for k,v in PINS.items()},'B700':b,'H600':h,
 'cpu_s':time.process_time()-cpu,'wall_s':time.monotonic()-t,'peak_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
 dest=D/'aggregate.json';res=(json.dumps(r,sort_keys=True,separators=(',',':'))+'\n').encode()
 with dest.open('xb') as f:f.write(res)
 print(sha(res),r['cpu_s'],r['peak_kib'],flush=True)
if __name__=='__main__':main()
