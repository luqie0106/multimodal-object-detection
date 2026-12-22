"""Evaluate pairs *after* blind data is sealed. This is NOT a verb-label evaluation."""
from entry import *
from itertools import product
def main():
 os.chdir(R);manifest=load(D/'class-seal.json');assert manifest['prediction_sha']==sha(D/'blind-native.json.gz')
 C=cmod();b=C.load('B');ann=defaultdict(list)
 for a in b['annotations']:
  if not a.get('iscrowd'):ann[a['image_id']].append((a['category_id'],a['bbox']))
 lookup={im['file_name']:im for im in b['images']};sg={r['file']:r['scene'] for r in roster()};T={};nq=0
 for fn,ds in load(D/'seal-96.json')['rows'].items():
  p=D/'blind'/(Path(fn).stem+'.json.gz');assert sha(p)==ds;payload=load(p);r=payload['pairs'];im=lookup[fn];objs=ann[im['id']];xy=np.array([x[1] for x in objs],float).reshape(-1,4);xy[:,2:]+=xy[:,:2];cls=np.array([x[0] for x in objs]);wh=np.array(payload['wh']*2);g=xy/wh
  if len(g)==0:continue
  sub=C.iou(g,np.array([x[3] for x in r]));obj=C.iou(g,np.array([x[4] for x in r]));person=np.flatnonzero(cls==0);pairs=[(j,MAP[row[0]]) for j,row in enumerate(r) if row[0] in MAP and row[2]>.001];nq+=len(pairs)
  def close(i,j):
   gap=np.maximum(0,np.maximum(xy[i,:2],xy[j,:2])-np.minimum(xy[i,2:],xy[j,2:]));return np.linalg.norm(gap)<=.25*(xy[i,3]-xy[i,1])
  for thr in (.50,.75):
   for arm,offset in [('T',0),('S',1)]:
    uniq=set();hit=0
    for j,c in pairs:
     ii=person[sub[person,(j+offset)%len(r)]>=thr];jj=np.flatnonzero((cls==c)&(obj[:,j]>=thr))
     qq=[(int(i),int(k)) for i,k in product(ii,jj) if i!=k and close(i,k)]
     if qq:hit+=1;uniq.update(qq)
    T[(fn,str(thr),arm)]=(hit,uniq)
 out={}
 for th in ('0.5','0.75'):
  for arm in 'TS':
   q=[(fn,hit,s) for (fn,t,a),(hit,s) in T.items() if t==th and arm==a];out[th+arm]={'n_distinct_gt_pairs':sum(len(u) for _,_,u in q),'raw_queries_supported':sum(h for _,h,_ in q),'distinct_scenes':len({sg[fn] for fn,h,_ in q if h}),'query_rows_evaluated':nq}
 save(D/'relations.json',{'spatial_proxy_only':True,'source_blind_sha':sha(D/'seal-96.json'),'counts':out});print('relations sealed')
if __name__=='__main__':main()
