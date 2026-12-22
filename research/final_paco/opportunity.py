"""GT-only diagnosis following B96 irrevocable blind seal; never used to select readout."""
from assemble import *
def main():
 os.chdir(ROOT);sys.path.insert(0,str(ROOT));from collections import Counter
 import e05_competition_eval as E
 seal=load(D/'class-seal.json');assert sha(D/'blind-B.json.gz')==seal['native_sha'];bb=cc().load('B');raw=read('B');ys=defaultdict(list);P={k:cc().load(k) for k in 'FRD'};P['F']=P['F']['rows'];fit=load(D/'fit.json')['pair_types']; rr=[]
 for a in bb['annotations']:
  if not a['iscrowd']:ys[a['image_id']].append(a)
 for im in bb['images']:
  n=im['file_name']
  if n not in raw:continue
  sc,z=raw[n];w,h=z['wh'];g=ys[im['id']];cl=np.array([a['category_id'] for a in g]);xx=np.array([a['bbox'] for a in g],float).reshape(-1,4);xx[:,2:]+=xx[:,:2];xx/=np.array([w,h,w,h])
  old=np.vstack([rows[Path(n).stem] for rows in P.values()]);old=old[(old[:,3]>0)&(old[:,4]>0)];og=cc().iou(xx,cc().xy(old[:,1:5])).max(1)
  for j,b in enumerate(xx):
   support=set()
   for typ,v,*box in z['kept_whole_or_part']:
    if ':' not in typ or MAP[typ.split(':')[0]]!=cl[j] or area(box)<=0:continue
    x,y=ctr(box)
    if b[0]<=x<=b[2] and b[1]<=y<=b[3] and intersect(box,b)>=.8*area(box):support.add(typ)
   codes=['|'.join(r) for r in combinations(sorted(support),2)];rr.append((sc,n,j,int(cl[j]),float(og[j]),len(support),any(c in fit for c in codes)))
 out=[]
 for t in E.IOU_THRESHOLDS:
  v=[r for r in rr if r[3] in MAP.values() and r[4]<t];a=[r for r in v if r[5]>=2];b=[r for r in v if r[6]];out.append({'threshold':t,'within_mapped_classes_old_strict':len(v),'two_different_same_parent_parts_inside_GT':len(a),'with_A_supported_pair':len(b),'scenes_with_supported_pair':len({r[0] for r in b}),'supported_pair_by_class':dict(Counter(E.CLASSES[r[3]] for r in b))})
 save(D/'support-private.json.gz',rr);save(D/'support-summary.json',{'scope':'diagnostic oracle upper-stage support only, not detection or AP','thresholds':out,'private_sha':sha(D/'support-private.json.gz')})
if __name__=='__main__':main()
