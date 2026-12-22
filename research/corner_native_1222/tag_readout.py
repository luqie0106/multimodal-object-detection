"""No model replay: same common corner/offset tensors, why did decoded boxes change for T?"""
from pathlib import Path as P
import json,gzip,collections,hashlib,numpy as np,sys
R=P.home()/'projects/mmd';D=P.home()/'.local/share/mmd-q-ssd-20261221/truncation-1222/corner';E=D/'formal-e3/out'
L=R/'runs/research/dot62-blank-search-20261221/mature-ledger.json';assert hashlib.sha256(L.read_bytes()).hexdigest()=='e2a874cf29fcca6dacbf60ea5ababa9890f15ead22a408250c5a077abee897a6'
groups=collections.defaultdict(list)
for l in json.loads(L.read_text()):groups[l['s']].append(l)
from collections import Counter
out={a:dict(count=Counter(),thresholds={str(t):dict(unique_no_same_box=0,both_controls_endpoints_present=0,old_any_missing_both_pools=0,old_class_missing_both_pools=0,classes=Counter(),scenes=set()) for t in (.5,.75,.85,.9,.95)}) for a in ['O','S']}
def key(r):c,_,x,y,X,Y=r;return c,x,y,X,Y
def iou(gs,ps):
 d=np.maximum(0,np.minimum(gs[:,None,2:],ps[None,:,2:])-np.maximum(gs[:,None,:2],ps[None,:,:2])).prod(2)
 return d/np.maximum(1e-12,(gs[:,2:]-gs[:,:2]).prod(1)[:,None]+(ps[:,2:]-ps[:,:2]).prod(1)[None,:]-d)
sys.path.insert(0,str(R));import e05_competition_eval as A
for stem,g in groups.items():
 z=json.loads(gzip.decompress((E/(stem+'.json.gz')).read_bytes()));W,H=z['size']
 xy=np.array([r['bbox'] for r in g],float);xy=np.column_stack((xy[:,:2]-xy[:,2:]/2,xy[:,:2]+xy[:,2:]/2))*[W,H,W,H]
 y=np.array([A.CLASSES.index(r['c']) for r in g]);scores={}
 for arm in ['O','S','T']:
  rs=np.array(z['arms'][arm],float).reshape(-1,6);scores[arm]=iou(xy,rs[:,2:])*(y[:,None]==rs[None,:,0])
 for other,stat in out.items():
  a={key(r) for r in z['arms'][other]};b={key(r) for r in z['arms']['T']};p1={(r[0],r[1],r[2]) for r in a};p2={(r[0],r[3],r[4]) for r in a};stats=stat['count']
  stats['images']+=1;stats['images_changed_geometry']+=int(a!=b);stats['box_count_T']+=len(b);stats['new_boxes_T']+=len(b-a);stats['removed_control_boxes']+=len(a-b);stats['new_T_boxes_using_both_previously_retained_coordinates']+=sum((r[0],r[1],r[2]) in p1 and (r[0],r[3],r[4]) in p2 for r in b-a)
  best=scores['T'].max(1,initial=0);base=scores[other].max(1,initial=0)
  for t in (.5,.75,.85,.9,.95):
   v=stat['thresholds'][str(t)]
   for i in np.flatnonzero((best>=t)&(base<t)):
    r=key(z['arms']['T'][scores['T'][i].argmax()]);l=g[i]
    v['unique_no_same_box']+=1;v['both_controls_endpoints_present']+=int((r[0],r[1],r[2]) in p1 and (r[0],r[3],r[4]) in p2)
    v['old_any_missing_both_pools']+=int(max(l[p]['any'] for p in ['P2E2','P13E2'])<t);v['old_class_missing_both_pools']+=int(max(l[p]['same'] for p in ['P2E2','P13E2'])<t);v['classes'][l['c']]+=1;v['scenes'].add(l['sc'])
for a in out.values():
 for v in a['thresholds'].values():v['scenes']=len(v['scenes'])
with (D/'tag-readout.json').open('x') as f: json.dump(out,f,indent=1)
