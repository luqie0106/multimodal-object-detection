"""Pairwise teacher correspondence challenge. Only A700 annotations in fitting."""
from pairs import *
import torch, time,random,copy,resource
from torch import nn
import torch.nn.functional as F
from torchvision.ops import box_iou,clip_boxes_to_image,batched_nms
from torchvision.models.detection._utils import BoxCoder
S0=NV/'codex-new-boxes-1222'; L=S0/'out/landing'; PIN='17baea0a2458f251c775400399022716351eccea60b1395aa999975ba2af6b3e'
def cb(s):
 ix={Path(r['file_name']).stem:i for i,r in enumerate(json.loads((ROOT/'runs/data/mmd-r11-coco/train.json').read_bytes())['images'])}
 assert len(ix)==1400
 def get(k):
  assert k in s
  row=torch.load(S0/'cache'/f'{ix[k]:04}.pt',weights_only=True,map_location='cpu')
  assert row['key']==k and row['x'].shape==(len(row['proposal']),1024)
  return row
 return get
def origin():
 assert sha(L/'epoch-10.pt')==PIN
 z=torch.load(L/'epoch-10.pt',map_location='cpu',weights_only=True);assert z['steps']==700
 c=nn.Linear(1024,13);r=nn.Linear(1024,4)
 for n,head in [('cls',c),('reg',r)]:head.load_state_dict({w:z['model']['O.'+n+'.'+w] for w in ['weight','bias']})
 return c,r,z
def build():
 ab,adb=database('A');sorted_names=sorted(ab);assert len(sorted_names)==700
 src=cb(ab);cls,_,_=origin();sg=load('S')['scene_groups'];dg={}
 assignments=torch.load(L/'assign.pt',weights_only=True,map_location='cpu')
 for k in sorted_names:
  a=src(k); rr=ab[k];p=a['proposal'];gx=np.array([u['b'] for u in rr])
  v=iou(gx,p.numpy()/np.array([1024,576]*2)); js=v.argmax(1); vv=v.max(1);pp=cls(a['x'][js]).detach().softmax(1).numpy(); y=assignments[k][0][0]
  for i,g in enumerate(rr):
   ix=js[i];cc=g['c']+1
   if vv[i]>=.5 and int(y[ix])==cc:
    dg[g['id']]=dict(s=k,scene=str(sg[k]),j=int(ix),c=cc,x=a['x'][ix].clone(),score=float(pp[i,cc]),pr=pp[i],size=float(np.sqrt(np.prod(gx[i,2:]-gx[i,:2]))))
 srcz=json.loads(gzip.decompress((T/'pairs.private.json.gz').read_bytes()))['A'];dest=defaultdict(list)
 for i,b in srcz:
  if i in dg and b in dg and dg[i]['c']==dg[b]['c'] and dg[b]['score']>dg[i]['score'] and dg[b]['pr'].argmax()==dg[b]['c']:dest[i].append(b)
 rows=[]
 for a,v in sorted(dest.items()):
  b=max(v,key=lambda a:(dg[a]['score'],a))
  rows.append((a,b))
 # Each pair-swap uses exactly the same multiset of teacher logits; donor in another scene,
 # same class, same or similar scale (factor <=2), probability gap <= .10, fixed no scan.
 possible=[]
 for i,(a,b) in enumerate(rows):
  for j,(c,d) in enumerate(rows[:i]):
   if dg[b]['c']!=dg[d]['c'] or dg[b]['scene']==dg[d]['scene']:continue
   sd=abs(np.log2(dg[b]['size']/dg[d]['size']));pd=abs(dg[b]['score']-dg[d]['score'])
   if sd<=1 and pd<=.1:possible.append((pd+sd*.1,a,c,i,j))
 taken=set();ex=[]
 for _,_,_,i,j in sorted(possible):
  if i in taken or j in taken:continue
  taken.update([i,j]);a,b=rows[i];c,d=rows[j];ex.extend([(a,b,d),(c,d,b)])
 assert Counter(b for a,b,d in ex)==Counter(d for a,b,d in ex)
 groups=Counter(dg[a]['scene'] for a,b,d in ex);cats=Counter(dg[a]['c']-1 for a,b,d in ex)
 jsonfile(T/'mechanism.json',dict(frozen_A700_checkpoint=PIN,all_gt_with_trainable_proposal=len(dg),easy_teacher_opportunities=len(rows),matched_actual_intervention=len(ex),classes=dict(cats),distinct_scenes=len(groups),scene_counts=sorted(groups.values(),reverse=True),mean_abs_T_S_prob=float(np.mean([abs(dg[b]['score']-dg[d]['score']) for a,b,d in ex])) if ex else None))
 if not ex:return
 pack={'source':[dg[a]['s'] for a,b,d in ex],'j':[dg[a]['j'] for a,b,d in ex],'cls':[dg[a]['c'] for a,b,d in ex],
       'T':torch.tensor(np.stack([dg[b]['pr'] for a,b,d in ex])),'S':torch.tensor(np.stack([dg[d]['pr'] for a,b,d in ex])),'scene':[dg[a]['scene'] for a,b,d in ex],'fold':'A'}
 torch.save(pack,T/'peer_cache.private.pt')
def fit():
 start=time.monotonic(); torch.set_num_threads(1);ab,_=database('A');keys=sorted(ab);get=cb(ab);assign=torch.load(L/'assign.pt',weights_only=True,map_location='cpu')
 ref,_,base=origin();keys=sorted(ab);images={k:j for j,k in enumerate(keys)};xx=torch.cat([get(k)['x'] for k in keys]);yy=torch.cat([assign[k][0][0] for k in keys]);assert xx.shape==(700*256,1024)
 z=torch.load(T/'peer_cache.private.pt',map_location='cpu',weights_only=True); idx=torch.tensor([256*images[k]+j for k,j in zip(z['source'],z['j'])]);xt=xx[idx]
 count=Counter(z['scene']);p=np.array([1/count[s] for s in z['scene']],float);p/=p.sum()
 arms=nn.ModuleDict({a:copy.deepcopy(ref) for a in ['O','T','S']});op=torch.optim.AdamW(arms.parameters(),lr=.0001,weight_decay=.01)
 # Independent adaptation optimizers as a frozen matched new phase; no optimizer-resume claim.
 # O/T/S each see identical native proposal/class CE batches. O also sees same difficult objects with
 # their hard class target; T and S interpolate that target with source distribution.
 def advance(i,rr):
  j=rr.choice(len(yy),512,replace=False);k=rr.choice(len(xt),32,replace=True,p=p);tar=yy[idx[k]];assert torch.equal(tar,torch.tensor(z['cls'])[k])
  op.zero_grad();loss=[]
  for a,m in arms.items():
   zz=m(xt[k]);h=F.cross_entropy(zz,tar);t=h if a=='O' else .5*h+.5*(-z[a][k]*zz.log_softmax(1)).sum(1).mean()
   l=F.cross_entropy(m(xx[j]),yy[j])+.1*t;l.backward();loss.append(float(l.detach()))
  norm=float(nn.utils.clip_grad_norm_(arms.parameters(),10.,error_if_nonfinite=True));op.step()
  return dict(loss=loss,grad=norm)
 rr=np.random.default_rng(46); picks=[]
 for i in range(350):
  g=advance(i,rr)
  if i in (0,31,349):
   picks.append(g)
   file=T/f'pair-step-{i+1:03}.pt';torch.save(dict(step=i+1,arms=arms.state_dict(),opt=op.state_dict(),rng=rr.bit_generator.state,torch_rng=torch.get_rng_state(),contract='A700, frozen-shared COCO features, CE + 0.1 matched, lr fixed 1e-4',dose=350,base=PIN),file)
   cp=torch.load(file,map_location='cpu',weights_only=False)
   assert cp['step']==i+1 and all(v['step']==i+1 for v in cp['opt']['state'].values())
   if i==31:
    advance(i+1,rr);expected={k:v.clone() for k,v in arms.state_dict().items()}
    for rep in range(2):
     cp=torch.load(file,map_location='cpu',weights_only=False);arms.load_state_dict(cp['arms']);op.load_state_dict(cp['opt']);rr.bit_generator.state=cp['rng'];torch.set_rng_state(cp['torch_rng'])
     if rep==0:advance(i+1,rr);assert all(torch.equal(expected[k],v) for k,v in arms.state_dict().items())
 jsonfile(T/'fit.json',dict(steps=350,checkpoint=sha(T/'pair-step-350.pt'),resume_readback=sha(T/'pair-step-032.pt'),picks=picks,images=700,rows=len(yy),hash=sha(Path(__file__)),cpu=time.process_time(),wall=time.monotonic()-start,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
if __name__=='__main__':
 torch.set_num_threads(1);{'build':build,'fit':fit}[sys.argv[1]]()
