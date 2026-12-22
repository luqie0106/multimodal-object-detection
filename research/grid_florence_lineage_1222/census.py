"""Enumerate the complete fixed high-IoU geometry cohort using stored banks and GT ledger."""
import os,sys,time,resource
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
H=Path.home();R=H/'projects/mmd';V=H/'.local/share/mmd-q-ssd-20261221';D=V/'astra-grid-florence-lineage-1222';G=V/'astra-grid-h600-1222';F=V/'dot-florence-native-1222'
sys.path.insert(0,str(V/'dot-pose-final-1222'));from freeze import sha,load,save
sys.path.insert(0,str(R));import e05_competition_eval as E
assert not os.environ['CUDA_VISIBLE_DEVICES'] and sys.executable.endswith('/envs/fusion/bin/python') and sorted(os.sched_getaffinity(0))==[2]
P=('P2E2','P13E2');T=(.75,.8,.85,.9,.95)
A=R/'runs/research/astra-mask-vanilla-extend-prep-20261221a/E5/score';N=V/'dot-null-slot-20261222/private'
def require(p,h):assert sha(p)==h,(str(p),sha(p));return p
def pin(p,h):return load(require(p,h))
for s in (G/'pool',F/'score'):
 f='RESULT.json' if s==G/'pool' else 'result.json'
 require(s/f,'bddd454ba461b22d5e7af3e6d04b9e56cf1678ad399d9068bc1fb9b1b933c148' if s==G/'pool' else '3e20ddc7125f5f56ab764af3160f760af3fc9294c1430e62e075c78c5f12d767')
L=pin(R/'runs/research/dot62-blank-search-20261221/mature-ledger.json','e2a874cf29fcca6dacbf60ea5ababa9890f15ead22a408250c5a077abee897a6')
g=pin(G/'sealed.json','cbef7ca91535b3a314f504399c705b84b147924935540375d6cca961383e6768')
fs=pin(F/'official/h600-complete.json','bb812f2291f4e29f6ce9f71ef5cb0eb4776833b285933f2175e98aeb03192560')
banks={('Grid',k):pin(G/(k+'.json.gz'),g['arms'][k]['sha256']) for k in 'TO'}
banks['Florence','T']=pin(F/'official/T.json.gz',fs['native_sha256']['T'])
ns=pin(G/'seal.json',g['source_native'])
# Geometry values in the archived prefilters and final official stores are not altered.
slots={
 ('P2E2','A'):(A/'P2E2-A.npz','70f5fd7e3e2ee3f945e07c3f992eecea139a52952e9fbd6ed7b4a9f99fda9c09'),('P13E2','A'):(A/'P13E2-A.npz','e56725cddbefb383cd0a35b4f0653ce3221f15d0fc83b27831c05b8f25309ee8'),
 ('P2E2','NULL'):(N/'P2E2-null-scores.npz','b7e1239fdc20af0ade1016c44a904e9f14e6e6375cf28cc0b84fae5c1e30f0d5'),('P13E2','NULL'):(N/'P13E2-null-scores.npz','9fdd4cb537ee05e1e18dc38ada083347597f96c80b96c67d4045271387a5be23')}
for p,k,d,h in [
 ('P2E2','GridT',G/'pool/P2E2-T.npz','ef7216359a5a6d50e6f9593478f7410dd54f120b07b105d296d09fd8bf59217e'),
 ('P13E2','GridT',G/'pool/P13E2-T.npz','943105325d3c9f0cf28815f4ee8039bfde03bb62a86976e70904d199447e6be5'),
 ('P2E2','GridO',G/'pool/P2E2-O.npz','4f601b4f829324f8d5343ca6fbf3b2f8d3cd37c2f4721ea6bc28469b6ac8d410'),
 ('P13E2','GridO',G/'pool/P13E2-O.npz','1690de2bbf312578c5394ab0cbb414654fbbb47498d94c36be7013df0bdca018'),
 ('P2E2','FlorenceT',F/'score/P2E2-T.npz','2725b98019d97750b95d54ce8aaa1786183632c7e4ec69338fc26d6d9e12664e'),
 ('P13E2','FlorenceT',F/'score/P13E2-T.npz','2b7e79c7ce4604c6ab982c20aeb281f8c29ac77fa50e66c80f064508a91dd13c')]:slots[p,k]=(d,h)
def run():
 start=time.monotonic();time0=time.process_time()
 ims=defaultdict(list)
 for i,r in enumerate(L):
  assert r['i']==len(ims[r['s']]);ims[r['s']].append((i,r))
 assert len(ims)==600 and len(L)==4028 and all(set(ims)==set(u) for u in banks.values())
 Afit=pin(R/'runs/data/mmd-r11-coco/train.json','c5447da8e96a149a91bf7fd6007258b99fa7ba01e26193ce26f785dd50b1c694')['images']
 sg=pin(R/'runs/val/mmd-r4a-scene-reviewed.json','2f81b0167c74afae5fb2ae193dafdd32b49ffa26d9dcd754158fdb5207e9deb2')['scene_groups'];seen={sg[n] for r in Afit if (n:=Path(r['file_name']).stem) in sg}
 new={s for s in ims if sg[s] not in seen};assert len(new)==145
 w={}
 for k,(p,h) in slots.items():
  with np.load(require(p,h),allow_pickle=False) as z:assert z['stems'].tolist()==list(ims) and z['winners'].shape==(4028,10);w[k]=z['winners']
 for p in P:assert ((w[p,'A']>=0)==np.array([r[p]['wins'] for r in L])).all()
 def boxes(rows):return [(int(r[0]),E.Box(int(r[0]),tuple(r[1:5]),r[-1]).xyxy) for r in rows]
 def raw(s):
  z=pin(G/'blind'/(s+'.json.gz'),ns[s]);h,w=z['img_shape']
  return [(r['cl'],(r['true'][0]/w,r['true'][1]/h,r['true'][2]/w,r['true'][3]/h)) for r in z['rows']]
 wanted=defaultdict(list);diag=defaultdict(Counter);seen_gt=defaultdict(set);oldcost={};rawcounts=Counter()
 for s,l in ims.items():
  rows={k:boxes(v[s]) for k,v in banks.items()};rp=raw(s) if not rows['Grid','T'] or len(rows['Grid','T'])!=len(rows['Grid','O']) else raw(s)
  assert len(rows['Grid','T'])==len(rows['Grid','O']) and [c for c,_ in rows['Grid','O']]==[c for c,_ in rows['Grid','T']]
  for i,r in l:
   c=E.CLASSES.index(r['c']);target=E.Box(c,tuple(r['bbox'])).xyxy
   for alg in ('Grid','Florence'):
    vv=[(j,z,E.iou(a,target)) for j,(z,a) in enumerate(rows[alg,'T'])]
    for p in P:
     for tau in T:
      if r[p]['any']>=tau:continue
      k=f'{p}|{alg}|{tau}';cc=diag[k]
      cc['old_missing']+=1;cc['old_missing_new145']+=s in new
      allnew=[(j,z,v) for j,z,v in vv if v>=tau];same=[(j,v) for j,z,v in allnew if z==c]
      if alg=='Grid':
       pre=any(z==c and E.iou(h,target)>=tau for z,h in rp)
       cc['pregate_grid_geom']+=pre;cc['strict_lost_before_pool_common_legal']+=pre and not same
      stage='no_new_any_geom' if not allnew else 'only_new_wrong_class' if not same else 'eligible_new_same_class'
      cc[stage]+=1;cc[stage+'_new145']+=s in new
      if not same:continue
      th=int(round((tau-.5)*20));wins={k:int(w[p,k][i,th]) for k in ('A','NULL',alg+'T')+((alg+'O',) if alg=='Grid' else ())}
      for j,u in same:
       d={'p':p,'alg':alg,'s':s,'gt':r['i'],'gidx':i,'tau':tau,'input_row':j,'native_iou':u,'scene':r['sc'],'c':c,'new145':s in new,'wins':wins}
       if alg=='Grid':d['O_same_row_iou']=E.iou(rows[alg,'O'][j][1],target)
       wanted[k].append(d)
      seen_gt[p,alg].add(s)
 for p in P:
  for alg in ('Grid','Florence'):
   final=w[p,alg+'T'];ctl=w[p,'NULL'];a=w[p,'A'];sel=np.array([r['s'] in seen_gt[p,alg] for r in L])
   for b,ref in [('A',a),('NULL',ctl)]:
    q=(final>=0)&(ref<0);r=(final<0)&(ref>=0)
    oldcost[p+'|'+alg+'|'+b]={'all_gained':q.sum(0).tolist(),'all_lost':r.sum(0).tolist(),'in_traced_frames_gained':(q&sel[:,None]).sum(0).tolist(),'in_traced_frames_lost':(r&sel[:,None]).sum(0).tolist()}
 save(D/'trace-roster.private.json.gz',wanted)
 save(D/'census.json',{'ledger':len(L),'novel_images':len(new),'census':diag,'separate_loss':oldcost,'trace_frames_by_pool_donor':{'|'.join(k):len(s) for k,s in seen_gt.items()},'trace_native_row_x_gt_thresholds':sum(map(len,wanted.values())),'trace_roster':sha(D/'trace-roster.private.json.gz'),'source':sha(Path(__file__)),'cpu_s':time.process_time()-time0,'wall_s':time.monotonic()-start,'rss_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
 print({k:v for k,v in load(D/'census.json').items() if k not in ('census','separate_loss')},flush=True)
if __name__=='__main__':run()
