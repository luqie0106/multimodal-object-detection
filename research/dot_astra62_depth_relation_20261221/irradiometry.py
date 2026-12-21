import cv2 as c, numpy as np, os, json, time, sys
from pathlib import Path
from scipy.spatial import cKDTree
from collections import Counter,defaultdict
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
c.setNumThreads(1);p=Path.cwd();start=time.monotonic()
sys.path.insert(0,str((p/'runs/research/astra-r7-guided-c2-paired-20261220a/source').resolve()));import census
B=census.load('B');A=census.load('A');ss=census.load('S')['scene_groups']
palnames=['bone','jet','rainbow','hot','inferno','magma','plasma','viridis','cividis','turbo','pink','twilight','deepgreen','winter','hsv','parula','autumn','cool','ocean','spring','summer','twilight_shifted']
pal={pal:c.applyColorMap(np.arange(256,dtype='uint8')[:,None],getattr(c,'COLORMAP_'+pal.upper()))[:,0,:].astype('float64') for pal in palnames}
trees={k:cKDTree(t) for k,t in pal.items()}; counts=Counter();out={}
for split,data in [('A',A),('B',B)]:
 out[split]=[];seen=set()
 for row in data['images']:
  s=Path(row['file_name']).stem;sc=str(ss[s]);seen.add(sc)
  f=p/'datasets/Train2000/infrared'/row['file_name'];x=c.imread(str(f),-1);assert x is not None
  if x.ndim==2:
   q=x.reshape(-1);num=len(np.unique(q[::13]));d=[str(x.dtype),1,x.shape[1],x.shape[0],num,0.,0.];palette=None;mono='single'
  else:
   q=x[::7,::7,:3].reshape(-1,3);v=np.ptp(q,axis=1);d=[str(x.dtype),3,x.shape[1],x.shape[0],len(np.unique(q[:,1])),float((v>3).mean()),float((v>15).mean())]
   if d[-2]<.01:palette=None;mono='equivalent gray'
   else:
    ix=np.random.default_rng(46).integers(0,len(q),768); y=q[ix].astype('float64')
    score=[]
    for pal,tr in trees.items():
      a,j=tr.query(y);score.append((np.median(a),-float((a<=8).mean()),pal,len(np.unique(j))))
    score.sort();palette=list(score[0]);mono='color'
  out[split].append([sc,s,mono,d,palette])
 print(split,len(out[split]),len(seen),Counter(q[2] for q in out[split]),time.monotonic()-start,flush=True)
r={k:{'formats':dict(Counter((x[3][0]+str(x[3][1])) for x in v)),'modes':dict(Counter(x[2] for x in v)),'qualified_palette':[x[-1] for x in v if x[-1] is not None and x[-1][0]<8 and x[-1][1]<=-.9],'median_strong_chroma_percent':float(np.median([x[3][-1] for x in v]))} for k,v in out.items()}
q=Path(__file__).parent;(q/'formats.json').write_text(json.dumps(r,indent=1));(q/'internal-frames.json').write_text(json.dumps(out));print(json.dumps(r),flush=True)
