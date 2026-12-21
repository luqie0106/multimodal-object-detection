import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
import sys,time,resource,math,json,contextlib,io,collections
from pathlib import Path
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
P=Path(__file__).resolve().parent
sys.path.insert(0,str(Path('runs/research/astra-r7-guided-c2-paired-20261220a-temp-off-r2/source').resolve()))
import census as C
np_thresh=[.50,.55,.60,.65,.70,.75,.80,.85,.90,.95]
picks={str(x):np_thresh.index(x) for x in [.50,.75,.85,.90,.95]}
def measure(gt):
 dim={r["id"]:(r["width"],r["height"]) for r in gt["images"]}
 tabs=collections.defaultdict(list)
 for r in gt["annotations"]:
  if r.get("iscrowd"):continue
  w,h=dim[r["image_id"]];x,y,bw,bh=r["bbox"]; q=np.array([x,y,x+bw,y+bh])
  for key in [str(w),str(w)+("-small" if min(bw,bh)<16 else "-other")]:tabs[key].append(q*np.array([1,1,1,1]))
 def Io(a,b):
  x=np.maximum(0,np.minimum(a[:,2:],b[:,2:])-np.maximum(a[:,:2],b[:,:2])).prod(1)
  ab=np.maximum(0,a[:,2:]-a[:,:2]).prod(1)+np.maximum(0,b[:,2:]-b[:,:2]).prod(1)
  return x/np.maximum(1e-9,ab-x)
 res={}
 for key,v in tabs.items():
  w=int(key.split("-")[0]); a=np.array(v);out={}
  for name,step in [('native',1),('input_1024',w/1024),('input_1024_stride4',4*w/1024)]:
   b=np.round(a/step)*step;m=Io(a,b)
   out[name]={x:int((m>=t).sum()) for x,t in [(str(k),k) for k in [.5,.75,.85,.9,.95,.99]]}
   out[name]['med_iou']=float(np.median(m))
  r=np.abs(a-np.rint(a))
  res[key]=dict(gt=len(a),edge_off_integer_gt_002=int((r.max(1)>.002).sum()),edge_off_integer_gt_02=int((r.max(1)>.02).sum()),examples_nonint=int((r.max(1)>.10).sum()),grids=out)
 return res
def evaluate(g,p,sel):
 with contextlib.redirect_stdout(io.StringIO()):
  q=g.loadRes(p)
  E=COCOeval(g,q,"bbox");E.params.imgIds=sel;E.params.maxDets=[1,10,100];E.evaluate();E.accumulate()
 pr=E.eval['precision'][:,:,:,0,-1]
 out={f'AP_{x}':float(100*pr[j][pr[j]>=0].mean()) for x,j in picks.items()};out['mAP']=float(100*pr[pr>=0].mean())
 ids={}
 for x,j in picks.items():
  a=set()
  for d in E.evalImgs:
   if d is None or d['aRng']!=E.params.areaRng[0]:continue
   a.update(int(r) for r,b,ign in zip(d['gtIds'],d['gtMatches'][j],d['gtIgnore']) if b and not ign)
  ids[x]=a
 return out,ids

def arm_rows(g,rows,phase):
 out=[];clips=0;nogood=0
 for img in g['images']:
  s=Path(img["file_name"]).stem
  q=np.array(rows[s],float); ii=np.argsort(-q[:,5],kind='stable'); q=q[ii];q=q[(q[:,3]>0)&(q[:,4]>0)&(q[:,5]>=.001)][:100]
  xy=C.xy(q[:,1:5])*np.array([img['width'],img['height']]*2)
  if phase is not None:
   n=np.round(xy-phase)+phase
   bad=(n[:,2:]<=n[:,:2]).any(1)
   nogood+=int(bad.sum());xy=np.where(bad[:,None],xy,n)
  xy[:,2:]-=xy[:,:2]
  for v,t in zip(q,xy):out.append(dict(image_id=img['id'],category_id=int(v[0]),bbox=t.tolist(),score=float(v[5])))
 return out,nogood
def main():
 start=time.monotonic()
 A=C.load('A');B=C.load('B');sc=C.load('S')['scene_groups']
 stem=lambda x:Path(x['file_name']).stem
 assert not {sc[stem(x)] for x in A['images']}&{sc[stem(x)] for x in B['images']}
 Cg=COCO(); Cg.dataset={**B,'info':{}}
 with contextlib.redirect_stdout(io.StringIO()): Cg.createIndex()
 im={x['id']:x for x in B['images']}; ann={x['id']:x for x in B['annotations']}
 ret=dict(label_census={'A':measure(A),'B':measure(B)},detectors={})
 for d in ['F','R','D']:
  rows=C.load(d)
  if d=='F':rows=rows['rows']
  arms={}
  live={};sizes={'all':sorted(im),'1920':sorted(k for k,v in im.items() if v['width']==1920),'640':sorted(k for k,v in im.items() if v['width']==640)}
  for a,ph in [('O',None),('T',0.),('S',.5)]:
   preds,deg=arm_rows(B,rows,ph);arms[a]={'degenerates_reverted':deg}
   for k,sl in sizes.items():
    ap,hs=evaluate(Cg,preds,sl);arms[a][k]=ap
    if k=='all':live[a]=hs
  paired={}
  for a,b in [('T','O'),('S','O'),('T','S')]:
   vals={}
   for k in picks:
    v0,v1=live[a][k]-live[b][k],live[b][k]-live[a][k]
    gs=lambda f: dict(n=len(f),scenes=len({sc[stem(im[ann[r]['image_id']])] for r in f}),by_size=dict(collections.Counter(f"{im[ann[r]['image_id']]['width']}-{'small' if min(ann[r]['bbox'][2:])<16 else 'other'}" for r in f)))
    vals[k]=dict(gain=gs(v0),loss=gs(v1))
   vals['mAP_pp']= {sz:arms[a][sz]['mAP']-arms[b][sz]['mAP'] for sz in sizes}
   paired[a+'-'+b]=vals
  ret['detectors'][d]=dict(arms=arms,paired=paired)
  print(d,{k:v['mAP_pp'] for k,v in paired.items()},flush=True)
 ret['sec']=time.monotonic()-start;ret['cpu_s']=time.process_time();ret['rss_MiB']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
 (P/'summary.json').write_text(json.dumps(ret,allow_nan=False,indent=2,sort_keys=True))
if __name__=='__main__':main()
