"""Seal B700 predictions first. New process then computes official 12-class AP and TP identity changes."""
from readout import *
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import e05_competition_eval as E
from torchvision.models.detection.roi_heads import RoIHeads
from torchvision.ops import box_convert
@torch.no_grad()
def blind():
 keys=sorted(Path(n).stem for n in (ROOT/'runs/research/c3r-20261214a/B.txt').read_text().splitlines())
 assert len(set(keys))==700;source=cb(keys);base,bb,_=origin(); c=torch.load(T/'pair-step-350.pt',weights_only=False,map_location='cpu')
 ms=nn.ModuleDict({k:copy.deepcopy(base) for k in ['O','S','T']});ms.load_state_dict(c['arms']);assert all(torch.isfinite(t).all() for t in ms.state_dict().values())
 ms['F']=base;res={a:{} for a in ms};fps={}
 # Same torchvision implementation and BoxCoder as #290; exact native row readback checked by hash against sealed initial.
 roi=RoIHeads(None,None,None,.5,.5,512,.25,(10.,10.,5.,5.),.001,.70,300);size=(576,1024)
 for s in keys:
  row=source(s);x=row['x'];p=row['proposal'];reg=(row['delta']+bb(x)).repeat(1,13)
  for k,m in ms.items():
   b,v,l=roi.postprocess_detections(m(x),reg,[p],[size]);b=box_convert(b[0].double(),'xyxy','cxcywh');b=b/b.new_tensor([1024,576]*2)
   res[k][s]=[[l0-1,*q,v0] for l0,q,v0 in zip(l[0].tolist(),b.tolist(),v[0].tolist())]
 orig=json.loads(gzip.decompress((L/'O.json.gz').read_bytes()));assert set(orig)==set(keys)
 assert all(np.array_equal(np.asarray(orig[s]),np.asarray(res['F'][s])) for s in keys)
 seal={}
 for k,bank in res.items():
  u=T/(k+'-B700.private.json.gz');jsongz(u,bank);seal[k]=sha(u)
 jsonfile(T/'native-receipt.json',dict(sha=seal,init_exact_all_700=True,init_sealed_file=sha(L/'O.json.gz'),B_GT_read_in_export=False,src=sha(Path(__file__)),rows={k:sum(map(len,v.values())) for k,v in res.items()}))
def score():
 seal=json.loads((T/'native-receipt.json').read_bytes());gt,ids=database('B');sg=load('S')['scene_groups'];gt={s:rr for s,rr in sorted(gt.items())}
 def cv(b):
  u=np.array(b);return tuple(np.r_[(u[:2]+u[2:])/2,u[2:]-u[:2]])
 truth={s:[E.Box(r['c'],cv(r['b'])) for r in rr] for s,rr in gt.items()};raw={};summary={}
 th=E.IOU_THRESHOLDS
 for k,r in seal['sha'].items():
  u=T/(k+'-B700.private.json.gz');assert sha(u)==r
  bank=json.loads(gzip.decompress(u.read_bytes()));pr={s:[E.Box(int(a[0]),tuple(a[1:5]),a[5]) for a in bank[s]] for s in gt}
  scores=E.score_competition(truth,pr);hit={}
  for s,rr in gt.items():
   pred=E.top_predictions(pr[s]);y=np.asarray([r['b'] for r in rr]);ids0=np.array([r['c'] for r in rr]);got=np.zeros((len(rr),len(th)),bool)
   if pred:
    ixs=iou(xy(np.array([p.xywh for p in pred])),y);cat=np.array([b.category for b in pred])
    for j,t in enumerate(th):
     for idx,c in enumerate(cat):
      a=(ids0==c)&(ixs[idx]>=t)&~got[:,j]
      if a.any(): ii=np.where(a,ixs[idx],-1.).argmax();got[ii,j]=True
   hit[s]=got
  raw[k]=hit;summary[k]=dict(official=scores,tp=[int(v) for v in sum(h.sum(0) for h in hit.values())])
 d={}
 for k in ['S','O','F']:
  a=np.concatenate(list(raw['T'].values()));b=np.concatenate(list(raw[k].values()))
  d[k]=dict(map_pp=100*(summary['T']['official']['mAP50-95']-summary[k]['official']['mAP50-95']),gt_added=(a&~b).sum(0).tolist(),gt_lost=(b&~a).sum(0).tolist())
  cts=defaultdict(Counter)
  for s,rr in gt.items():
   for j,r in enumerate(rr):
    c=r['c'];t0=raw['T'][s][j];b0=raw[k][s][j]
    for i in (0,5,8):
     if t0[i] and not b0[i]:cts[str(i)+':added'][str(c)]+=1
     if b0[i] and not t0[i]:cts[str(i)+':lost'][str(c)]+=1
  d[k]['byclass']=dict((i,dict(v)) for i,v in cts.items())
 jsonfile(T/'result.json',dict(scope='native B700 scene-held-out, no mature-pool replay/no GPU',images=len(gt),scenes=len(set(sg[s] for s in gt)),targets=len(ids),arms=summary,T_minus=d,weights=sha(T/'pair-step-350.pt'),source=sha(Path(__file__)),eval_sha=sha(Path(E.__file__))))
if __name__=='__main__':
 torch.set_num_threads(1);{'blind':blind,'score':score}[sys.argv[1]]()
