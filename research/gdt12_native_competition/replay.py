from collections import Counter
from dataclasses import replace
import gzip, hashlib, json, os, resource, sys, time
from pathlib import Path
import numpy as np
ROOT=Path.cwd()
R=ROOT/'runs/research'
sys.path.insert(0,str(ROOT))
from e05_competition_eval import Box,CLASSES,IOU_THRESHOLDS as T, iou, valid_box, top_predictions
P={
 'e05':(ROOT/'e05_competition_eval.py','22e1ed8895aa9081875fd4385369caa3cf64fad89a6a3bbbd102f1f57ce728a2'),
 'REF':(R/'r24-a-20261215/parents.npz','fb3666d928812f9f0ad4d05b6855e2f3d830dd3fe5847c1c884e032af231302a'),
 'F':(R/'r19-lf-e0-20261215a/inputs/B.json','75abddeb667e48ec0f2065b59aae091b17f530c2e5cbe535092d7d3c433f0ddc'),
 'R':(R/'r20-lgf-20261215a/R/B.json.gz','a302bed6aabf1ddbc8f37e049430acd7bcfe398435ab6129f07fc2177f4c84c7'),
 'D':(R/'r20-lgf-20261215a/D/B.json.gz','51e15e9dd2259de5e5b1b3ad8bacc86d9e7fd43e44a0dd38436a89a252db9cb0'),
 'GD':(R/'gd-t12-20261217a/native.jsonl','6af1b9745f1c4a691ce67da793e295b1ab569e37c9cd954146c8bd890f7d72ae'),
 'gt':(R/'c3r-20261214a/B.json','3a5e334c61ebf374c2dd00e3213503171b71564f71c5ac66ea538074ce12a34a'),
 'split':(R/'c3r-20261214a/split.json','d17a87e550f0bef689b9fba5b6e3b46882f6c820addfdc6b75f66f314036f2d3'),
 'Hmeta':(R/'hybrid-qf-b2-guidance-h600-prep-20261218a/prepared/identity.json','f37203a873ba56e7d39203e264711a1b7a88588fa9835d3913b5e5abfed173d0'),
 'assess':(R/'ap-preservation-a-20261216a/assess.py','8489724d31cfff6d7f11cfc85e6493d5e01022a5043123bc7076363b7b1cf94d'),
 'cluster':(R/'r20-lgf-20261215a/src/clusters.py','8bdc5434914083740df6e766058772a17040cb89521f6e5103d5ab2c24e3005f'),
 'single':(R/'r20-lgf-20261215a/src/single.py','46481b697bce31316ec2984a5a7f6d3a6c4710091cdf4e118bff45d3dc10c66d'),
 'ledger':(R/'r20-lgf-20261215a/src/w3_coverage_ablation.py','bbb0b50b4842cce636a9b9b70ba6e52dad4c06a449770b2aa61b7feeab76bdd2'),
 'paired':(R/'r22-kiro-20261215/r22.py','504c311eebdf382b5457b1387f3d33f57c569bb4062c7eee6789a03e2cd996db'),
 'hist':(R/'r20-lgf-20261215a/results/D1_W0.npz','b4e74c23324901bf86fdaae615df55d052b4d2073b984a862c77561cf7f84611'),
}
ARMS=('REF','G-GD','G-3','R-GD','R-3')
SRC=('F','R','D','GD')
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()
def checked(key):
 path,h=P[key]
 assert sha(path)==h,key
 return path
def read(p):
 with (gzip.open if p.suffix=='.gz' else open)(p,'rt') as f:return json.load(f)
def write(p,d):
 p2=p.with_suffix(p.suffix+'.tmp')
 with p2.open('x') as f:
  json.dump(d,f,allow_nan=False,default=lambda v:v.tolist(),ensure_ascii=False,separators=(',',':'))
  f.write('\n')
 assert not p.exists(); p2.rename(p)
def asbox(r):
 c,*b,p=r
 assert c==int(c)
 k=Box(int(c),tuple(map(float,b)),float(p)); assert valid_box(k), r
 return k
def row(b):return [b.category,*b.xywh,b.confidence]
def coverage_ious(rows,refs):
 if not rows or not refs:return np.zeros((len(rows),len(refs)))
 a=np.asarray([[b.category,*b.xyxy] for b in rows]); b=np.asarray([[b.category,*b.xyxy] for b in refs])
 return ov(a,b)
def ov(a,b):
 wh=np.maximum(0,np.minimum(a[:,None,3:],b[None,:,3:])-np.maximum(a[:,None,1:3],b[None,:,1:3]))
 inter=wh[:,:,0]*wh[:,:,1]
 aa=np.prod(a[:,3:]-a[:,1:3],axis=-1);ba=np.prod(b[:,3:]-b[:,1:3],axis=-1)
 return inter/(aa[:,None]+ba[None,:]-inter)*(a[:,0:1]==b[None,:,0])
def options(ref, candidates, source):
 # candidates is [(original ID, box)] in original file order.
 geom={};reserve=None
 p=sorted(enumerate(candidates),key=lambda z:-z[1][1].confidence)
 selected=[(i,n,j,b) for i,(n,(j,b)) in enumerate(p) if b.confidence>=.001]
 x=coverage_ious([r[-1] for r in selected],ref)
 for k,(rank,ordid,native_id,b) in enumerate(selected):
  hit=np.flatnonzero(x[k]>=.70)
  # Candidate must not be a copy masquerading as an active replacement.
  if len(hit)==1:
   j=int(hit[0])
   if j not in geom and max(abs(a-z) for a,z in zip(ref[j].xywh,b.xywh))>1e-12:
    geom[j]=(rank,source,ordid,native_id,b)
  if reserve is None and x[k].max(initial=0.)<.50:
   reserve=(rank,source,ordid,native_id,b)
 return geom,reserve
def act(ref, banks):
 boxes={}; rsvs={}
 for source,b in enumerate(banks): boxes[source],rsvs[source]=options(ref,b,source)
 d3={}
 for j in set().union(*(box.keys() for box in list(boxes.values())[:3])):
  d3[j]=min((boxes[s][j] for s in range(3) if j in boxes[s]),key=lambda z:z[:3])
 gd=boxes[3]
 c=set(d3)&set(gd)
 joint=None
 if c:
  j=min(c,key=lambda i:(max(d3[i][0],gd[i][0]),d3[i][0]+gd[i][0],i))
  joint=j,gd[j],d3[j]
 r3=min((rsvs[s] for s in range(3) if rsvs[s] is not None),key=lambda z:z[:3],default=None)
 rgd=rsvs[3]
 reserve=(99,rgd,r3) if rgd is not None and r3 is not None else None
 return joint,reserve,(len(d3),len(gd),len(c),int(r3 is not None),int(rgd is not None))
def bank(name,stems):
 d=read(checked(name));r=d.get('rows',d)
 assert set(r)==set(stems) and all(0<len(v)<=300 for v in r.values()),name
 return r
def parse_gd(d):
 w,h=d[1]
 assert len(d[2])==300 and len({v['query'] for v in d[2]})==300 and w>0 and h>0
 out=[]
 for z in d[2]:
  x,y,r,b=z['xyxy']; assert 0<=x<r<=w and 0<=y<b<=h and type(z['class'])==int and 0<=z['query']<900
  box=asbox([z['class'],(x+r)/(2*w),(y+b)/(2*h),(r-x)/w,(b-y)/h,z['score']])
  out.append((z['query'],box))
 assert [b.confidence for _,b in out]==sorted([b.confidence for _,b in out],reverse=True)
 return d[0],tuple(d[1]),out
def seal(out):
 checked('e05')
 with np.load(checked('REF'),allow_pickle=False) as f:
  stems=f['stems'].tolist(); coords=f['boxes'].reshape(700,100,4)
  cls=f['cls'].reshape(700,100); conf=f['confidence'].reshape(700,100)
 assert len(stems)==len(set(stems))==700 and stems==sorted(stems)
 refs={s:[asbox([cls[i,j],*coords[i,j],conf[i,j]]) for j in range(100)] for i,s in enumerate(stems)}
 assert all(top_predictions(ref)==ref for ref in refs.values())
 native=[bank(x,stems) for x in SRC[:3]]
 ords={}
 with checked('GD').open() as f:
  for line in f:
   s,dim,b=parse_gd(json.loads(line));assert s not in ords
   ords[s]=(dim,b)
 assert set(ords)==set(stems)
 hm=read(checked('Hmeta')); h600=set(hm['val']); h371=set(hm['old'])
 assert len(h600)==600 and h371<=h600 and len(h371)==371
 # Archive only non-sensitive manifest counts; no mature prediction or labels opened.
 hscope=dict(B700=len(stems),H600_1280=len(h600),H371_B2=len(h371),
             B700_overlap_with_H600_1280=len(set(stems)&h600),B700_overlap_with_H371_B2=len(set(stems)&h371))
 avail=Counter();picked={}
 for s in stems:
  ref=refs[s]; nr=[[(i,asbox(x)) for i,x in enumerate(rr[s])] for rr in native]+[ords[s][1]]
  g,q,n=act(ref,nr)
  d,u,c,r,v=n
  avail.update(dict(geometry_3_images=int(d>0),geometry_GD_images=int(u>0),geometry_both_images=int(c>0),
                    geometry_common_candidate_seats=c,geometry_3_only_images=int(d>0 and u==0),
                    geometry_GD_only_images=int(u>0 and d==0),geometry_seat_disjoint_images=int(d>0 and u>0 and c==0),
                    reserve_3_images=r,reserve_GD_images=v,reserve_both_images=r*v,
                    reserve_GD_only_images=v*(1-r),reserve_3_only_images=r*(1-v)))
  picks={}
  for (a,b),v in ((('G-GD','G-3'),g),(('R-GD','R-3'),q)):
   if v is None:continue
   j,*ds=v
   for label,z in zip((a,b),ds):
    rank,src,ordid,ident,box=z
    assert box is nr[src][ordid][1] and ident==nr[src][ordid][0]
    if label.startswith('G'):assert box.category==ref[j].category
    picks[label]=[j,rank,SRC[src],ordid,ident,row(box)]
  if picks:picked[s]=picks
 p=out/'sealed-actions.json'
 write(p,dict(ref={s:[row(b) for b in ref] for s,ref in refs.items()},actions=picked,dimensions={s:ords[s][0] for s in stems},
              support=dict(avail),scope=hscope))
 write(out/'seal.json',dict(sha256=sha(p),script_sha=sha(Path(__file__)),pins={k:P[k][1] for k in ('REF','F','R','D','GD','Hmeta','e05')},scope=hscope,actions_support=dict(avail)))
 print('unlabeled sealed',avail,hscope,'cpu',time.process_time(),flush=True)
def checked_score(out):
 for k in ('gt','e05','split','assess','cluster','single','ledger','paired','hist'):checked(k)
 assert sha(out/'sealed-actions.json')==read(out/'seal.json')['sha256']
 assert sha(Path(__file__))==read(out/'seal.json')['script_sha']
 sys.path.insert(0,str(P['assess'][0].parent))
 import assess as S
 assert Path(S.__file__)==P['assess'][0]
 assert S.C.sha(S.C.SCENES)==read(checked('split'))['source']
 assert S.C.SPLITS['B']==P['gt'][0]
 stems,gt,dims=S.C.annotation('B')
 folds,groups,boot,masks=S.C.partition(stems,gt,'B')
 cnt=np.array([np.bincount([b.category for b in gt[s]],minlength=12) for s in stems])
 assert len(stems)==700 and cnt.sum()==5296 and len(set(groups.values()))==290
 w=np.vstack([np.ones(700,int),boot,*masks.values()])
 keys={(s,j):i for i,(s,j) in enumerate((s,j) for s in stems for j in range(len(gt[s])))}
 sealed=read(out/'sealed-actions.json'); acts=sealed['actions']; support=sealed['support']; scope=sealed['scope']
 assert stems==list(sealed['ref']) and {s:tuple(v) for s,v in sealed['dimensions'].items()}==dims
 refs={s:[asbox(x) for x in sealed['ref'][s]] for s in stems}
 results={}
 refscore={}
 native=[bank(x,stems) for x in SRC[:3]]
 # Per-target raw three-family maxima (not an AP Oracle and not used to select).
 raw_by_gt=[]
 for s in stems:
  xx=[asbox(b) for d in native for b in d[s]]
  raw_by_gt.extend(coverage_ious(xx,gt[s]).max(axis=0,initial=0).tolist())
 raw_new=np.asarray(raw_by_gt)[:,None]<np.asarray(T)
 assert raw_new.shape==(5296,10)
 for arm in ARMS:
  pp=refs.copy()
  selected={}
  src_mix=Counter();cls_mix=Counter()
  if arm!='REF':
   for s,choices in acts.items():
    if arm not in choices:continue
    seat,rank,src,ordid,ident,rr=choices[arm]
    before=refs[s][seat];new=replace(asbox(rr),confidence=before.confidence)
    assert new!=before and (not arm.startswith('G') or new.category==before.category)
    a=list(refs[s]);a[seat]=new
    assert top_predictions(a)==a and len(a)==100 and sum(x!=y for x,y in zip(a,refs[s]))==1
    pp[s]=a; selected[s]=(seat,before,new);src_mix[src]+=1;cls_mix[CLASSES[new.category]]+=1
   assert len(selected)==support['geometry_both_images' if arm.startswith('G') else 'reserve_both_images'],(arm,len(selected))
  z=S.assess_arm(pp,gt,stems,w,cnt,keys,None,arm)
  if arm=='REF':
   assert abs(z['ap'][0,0]-43.301305651336754)<1e-9
   hist=np.load(checked('hist'),allow_pickle=False)
   assert abs(z['ap'][1:601,:11]-hist['draws']).max()<1e-8
  else:
   new=z['winners']>=0;old=results['REF']['winners']>=0; rescue=new&~old;lost=old&~new
   selected_winners=np.zeros_like(new)
   duplicate=np.zeros(len(T),int);other=np.zeros(len(T),int);background=np.zeros(len(T),int)
   for s,(seat,before,bnew) in selected.items():
    ix=[keys[s,j] for j in range(len(gt[s]))]
    cover=max((iou(q.xyxy,bnew.xyxy) for q in gt[s] if q.category==bnew.category),default=0.)
    other_cover=max((iou(q.xyxy,bnew.xyxy) for q in gt[s] if q.category!=bnew.category),default=0.)
    own=z['winners'][ix]==seat
    selected_winners[ix]=own
    no_win=~own.any(axis=0)
    dup=no_win&(cover>=np.asarray(T))
    ot=no_win&~dup&(other_cover>=np.asarray(T))
    duplicate+=dup;other+=ot;background+=no_win&~dup&~ot
   wins=selected_winners.sum(axis=0)
   assert np.all(wins+duplicate+other+background==len(selected))
   z['diagnostics']=dict(actions=len(selected),source_mix=dict(src_mix),class_mix=dict(cls_mix),gain=rescue.sum(0),loss=lost.sum(0),
      competing_match= wins,selected_rescue=(rescue&selected_winners).sum(0),selected_raw_novel_match=(selected_winners&raw_new).sum(0),
      selected_raw_novel_rescue=(rescue&selected_winners&raw_new).sum(0),duplicate_no_win=duplicate,wrong_class_overlap_no_win=other,background_or_localization_no_win=background,
      elected_NEW_into_formal_when_REF_covered=(rescue&results['REF']['covered']).sum(0),guaranteed_preserved_rows=70000-len(selected))
  results[arm]=z
 def cmp(a,b):
  x=results[a]['ap']-results[b]['ap']
  return dict(point=x[0],ci95=np.quantile(x[1:601],[.025,.975],axis=0).T,folds=x[601:606],fold_positive=(x[601:606]>0).sum(axis=0))
 C={a+'_'+b:cmp(a,b) for a,b in [('G-GD','REF'),('G-3','REF'),('G-GD','G-3'),('R-GD','REF'),('R-3','REF'),('R-GD','R-3')]}
 advance={}
 for a,b in [('G-GD','G-3'),('R-GD','R-3')]:
  advance[a]=all(o['point'][0]>0 and o['ci95'][0,0]>0 and o['fold_positive'][0]>=4 for o in (C[a+'_REF'],C[a+'_'+b]))
 h=dict(baseline_history_verified=True,images=len(stems),scene_count=len(set(groups.values())),gt_objects=int(cnt.sum()),
        support=support,scope=scope,ap_fields=S.META,armlist=ARMS,source_pins={k:v[1] for k,v in P.items()},
        scores={a:dict(ap=z['ap'][0],per_class=z['per_class'],TP=z['tp'].sum(0),FP=z['fp'].sum(0),diagnostics=z.get('diagnostics')) for a,z in results.items()},
        contrast=C,advance=advance,cpu_s=time.process_time(),peak_RSS_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 np.savez_compressed(out/'evaluation-ledger.npz',stems=stems,**{a+'_'+k:z[k] for a,z in results.items() for k in ('ap','winners','covered')})
 h['ledger_sha']=sha(out/'evaluation-ledger.npz');h['action_sha']=sha(out/'sealed-actions.json')
 write(out/'result.json',h)
 print('FORMAL_RESULT',dict(s={a:r['ap'][0,0] for a,r in results.items()},advance=advance),flush=True)
def smoke():
 main=Box(0,(.2,.2,.1,.1),.8);last=Box(1,(.8,.75,.1,.1),.5)
 refs=[main]+[Box(3,(.6,.6,.1,.1),.6)]*98+[last]
 near=Box(0,(.205,.205,.1,.1),.7);far=Box(0,(.5,.3,.1,.1),.6)
 g,r,k=act(refs,[[(0,main),(1,near),(2,far)],[],[],[(3,near),(4,far)]])
 assert g[0]==0 and g[1][3]==3 and g[2][3]==1 and r[0]==99 and r[1][3]==4 and r[2][3]==2
 assert act(refs,[[],[],[],[(3,near),(4,far)]])[:2]==(None,None)
 print('SMOKE OK deterministic native/query IDs, exact copy rejection, and no unpaired action')
if __name__=='__main__':
 mode=sys.argv[1]
 if mode=='smoke':smoke()
 else:
  assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and len(os.sched_getaffinity(0))==1
  p=Path(sys.argv[2]).resolve()
  {'seal':seal,'score':checked_score}[mode](p)
