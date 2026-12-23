"""Locked, reviewed fixed CPU E05 stage. No label read before all required predictions."""
import os,sys,fcntl,io,importlib.util,math
from pathlib import Path
from stage import R,D,OLD,AUTH,N,rd,gz,sha,pin,atomic,emit,setup,ARMS,data_guard
E05='22e1ed8895aa9081875fd4385369caa3cf64fad89a6a3bbbd102f1f57ce728a2'
B1='d637feab87546d53d85e8675ef9c1684f1afbe21e1695292d8cc03eada335c4f'
REF='2be67b1e5cb2363631142e3a6679734447e48fa3e84d01b91fe55fb0fb9f370d'
def mod(p,h):
 s=importlib.util.spec_from_file_location(p.stem,pin(p,h)); m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def score(phase):
 gate=data_guard()
 review=rd(D/'independent-review.json')
 N(review['decision']=='PASS_EXACT_FIXED_250_CPU_E05' and review['authority']==AUTH,'independent release required')
 for n in ('stage.py','score.py','donor.py'):pin(D/n,review['source_sha256'][n])
 inputs=D/'input-seal.json'
 v=rd(inputs);i=sha(inputs)
 N(v['REF']==REF and v['labels_read'] is False and v['head']=='de8913d3781816ebd0369246bd9c7cbafada08d15304b01ab189a5f2dff4fc78' and v['source_sha256']==review['source_sha256']['stage.py'] and v['donor_loader_sha256']==review['source_sha256']['donor.py'],'input authority')
 cand=('Z','T','C','CT')
 if phase=='initial':N(not (D/'initial-result.json').exists(),'initial existing')
 else:
  k=rd(D/'conditional.json'); y=rd(pin(D/'initial-result.json',k['initial_result_sha256'])); po={a:q['full_pct'][0] for a,q in y['arms'].items()}
  want='ZT' if po['T']>=po['C'] else 'CZ'
  N(po['CT']>max(po['REF'],po['T'],po['C']) and k['arm']==want and k['input_seal_sha256']==i,'no conditional execution without strict superiority')
  cand+=(want,)
 inp={'REF':pin(OLD/'s0-REF.json.gz',REF)}
 for a in cand:
  j=rd(D/f's0-{a}.seal.json')
  N(j['arm']==a and j['input_seal_sha256']==i and j['labels_read'] is False and j['images']==600 and j['slots']==29+len(ARMS[a]) and j['weight']==52.5+2*len(ARMS[a]),'prediction shape/seal')
  inp[a]=pin(D/f's0-{a}.json.gz',j['bank_sha256'])
 M,spec,stems,_,dims,scene=setup()
 N(spec['manifest']==v['roster'],'sealed REF roster')
 for a,p in inp.items():N(list(gz(p))==stems,'all labels-free banks in exact order')
 area=rd(pin(R/'runs/val/mmd-r4-claude-diagnostics/scene_lists.json','130c5025503c85d13d6a2634d968052f67df1267370f0b7bd4301837ec4a5964'))
 nov=set(area['novel']);N(len(nov)==145 and nov<=set(stems),'frozen 145')
 from e05_competition_eval import Box,score_competition,CLASSES
 import e05_competition_eval as E
 import numpy as np
 pin(Path(E.__file__),E05)
 BA=mod(R/'runs/research/astra-fusion-round3-b1-20261219a-source/b1.py',B1)
 fold=rd(pin(R/spec['folds']['path'],spec['folds']['sha256']))['folds']
 group={r['stem']:(str(r['scene']),f) for f,rows in enumerate(fold) for r in rows}
 N(set(group)==set(stems) and all(group[s][0]==str(scene[s]) for s in stems),'shared scene layout')
 observed={'authorization':AUTH,'input_seal_sha256':i,'review_sha256':sha(D/'independent-review.json'),'predictions':{a:sha(p) for a,p in inp.items()},'phrase':'inputs and predictions independently sealed before labels','phase':phase,'labels_read':False}
 emit(D/f'{phase}-before-labels.json',observed)
 gate['labels']=True
 gt=M.truth(R,spec,stems)
 N(sum(map(len,gt.values()))==4028,'frozen target universe')
 w,n=BA.get_weights(E,np,group,stems,nov,gt);scores={};win={}
 for a,p in inp.items():
  if phase!='initial' and a!=want:
   rr=y['arms'][a];ff=pin(D/f'{a}-winners.npz',rr['winner_sha256'])
   with np.load(ff,allow_pickle=False) as q:
    N(q['stems'].tolist()==stems,'reused score roster');win[a]={k:q[k] for k in ('winners','ap','per_class')}
   scores[a]=rr;continue
  rows=gz(p)
  q=BA.assess(E,np,gt,rows,stems,w,n,lambda:None,official=True)
  win[a]=q
  f=D/f'{a}-winners.npz';buf=io.BytesIO()
  np.savez_compressed(buf,stems=np.asarray(stems),**{k:q[k] for k in ('winners','ap','per_class')});atomic(f,buf.getvalue())
  subsets={}
  for key,choose in [('novel145',nov),('shared455',set(stems)-nov)]:
   g={s:gt[s] for s in stems if s in choose}; b={s:[Box(int(z[0]),tuple(z[1:5]),float(z[5])) for z in rows[s]] for s in g}
   v=score_competition(g,b)
   subsets[key]={'images':len(g),'gt':sum(map(len,g.values())),'mAP_pct':100*v['mAP50-95'],'by_iou_pct':{k:100*x for k,x in v['by_iou'].items()},'per_class_pct':{c:{k:100*x for k,x in t['by_iou'].items()} for c,t in v['per_class'].items()}}
  scores[a]={'full_pct':q['ap'][0,:11].tolist(),'full_class10_pct':dict(zip(CLASSES,q['per_class'].tolist())),'subsets':subsets,'winner_sha256':sha(f),'prediction_sha256':sha(p)}
  print('SCORED',a,scores[a]['full_pct'][0],flush=True)
 pairs=[('Z','REF'),('T','REF'),('T','Z'),('C','REF'),('C','Z'),('C','T'),('CT','REF'),('CT','C'),('CT','T')]
 if phase!='initial':pairs += [('CT',want)]
 ret={}
 for a,b in pairs:
  x,y0=win[a],win[b];da=x['ap']-y0['ap'];g=(x['winners']>=0)&(y0['winners']<0);l=(x['winners']<0)&(y0['winners']>=0)
  ret[f'{a}-{b}']={'full_pp':float(da[0,0]),'iou_pp':da[0,1:11].tolist(),'ci_scene95_pp':np.quantile(da[1:601,0],[.025,.975]).tolist(),'subset_pp':{k:scores[a]['subsets'][k]['mAP_pct']-scores[b]['subsets'][k]['mAP_pct'] for k in ('novel145','shared455')},'gained':g.sum(0).tolist(),'lost':l.sum(0).tolist(),'class10_pp':dict(zip(CLASSES,(x['per_class']-y0['per_class']).tolist()))}
 o={'outcome':'COMPLETE_EXACT_250_FIXED_E05_'+phase.upper(),'binding':sha(D/f'{phase}-before-labels.json'),'arms':scores,'paired':ret,'source_cluster_attribution':'UNVERIFIED: production path has no independently parity-verified source observer; never infer from nearest boxes','matched_control_policy':'joint strictly beats REF and both singles; strongest by unrounded full AP, tie T','gpu':False,'sam':False,'test1000':False,'production':False}
 p=D/f'{phase}-result.json';emit(p,o)
 if phase=='initial':
  z={a:q['full_pct'][0] for a,q in scores.items()}
  if z['CT']>max(z['REF'],z['T'],z['C']):
   emit(D/'conditional.json',{'initial_result_sha256':sha(p),'input_seal_sha256':i,'arm':'ZT' if z['T']>=z['C'] else 'CZ'})
if __name__=='__main__':
 m=sys.argv[1];N(m in ('initial','conditional') and os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU scoring only')
 N(os.sched_getaffinity(0)=={6} and os.nice(0)>=19,'CPU6 nice19')
 with open(R/'runs/ops/cpu-sidecar-guard-20261217a/replay-heavy.lock','rb') as l:
  fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB);score(m)
