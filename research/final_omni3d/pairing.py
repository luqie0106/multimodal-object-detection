"""Characterize *actual newly matched* targets and legacy exclusives, not raw overlaps."""
import os,json,gzip,sys,numpy as np
from collections import Counter,defaultdict
from native import D,ROOT,MAP,save
def main():
 os.chdir(ROOT);sys.path.insert(0,str(ROOT));import e05_competition_eval as E
 sys.path.insert(0,str(ROOT/'runs/research/astra-r7-guided-c2-paired-20261220a-temp-off-r2/source'));import census as C
 w=json.loads(gzip.decompress((D/'winners.private.json.gz').read_bytes()));B=C.load('B');aa=defaultdict(list)
 for a in B['annotations']:
  if not a['iscrowd']:aa[a['image_id']].append(a)
 r={a:C.load(a) for a in 'FRD'};r['F']=r['F']['rows'];ctx={}
 for im in B['images']:
  n=im['file_name'];gt=aa[im['id']];b=np.array([g['bbox'] for g in gt]).reshape(-1,4).astype(float);b[:,2:]+=b[:,:2];b/=np.array([im['width'],im['height'],im['width'],im['height']]);c=[g['category_id'] for g in gt];old=np.vstack([p[n.rsplit('.',1)[0]] for p in r.values()]);old=old[(old[:,3]>0)&(old[:,4]>0)];ctx[n]=(c,C.iou(b,C.xy(old[:,1:5])).max(1))
 out=[]
 for ti,t in enumerate(E.IOU_THRESHOLDS):
  T=set(map(tuple,w['T'][ti]));F=set(map(tuple,w['F'][ti]));g=T-F;l=F-T
  def stat(z):return {'n':len(z),'n_scenes':len({n for n,i in z}),'classes':dict(Counter(E.CLASSES[ctx[n][0][i]] for n,i in z)),'old_geom_absent':sum(int(ctx[n][1][i]<t) for n,i in z)}
  out.append({'t':t,'gained':stat(g),'lost':stat(l)})
 save(D/'paired-summary.json',{'iou':out,'note':'B96 exactly one image per scene; scene counts distinct per threshold. No H600.'})
if __name__=='__main__':main()
