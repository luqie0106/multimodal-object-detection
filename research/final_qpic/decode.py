"""Only frozen model-query outputs; no annotations, mature streams or labels."""
from entry import *
from torchvision.ops import batched_nms
def nms(rows):
 if not rows:return []
 # Ordered by confidence and original query-endpoint order; CPU single-thread.
 rows=sorted([r for r in rows if r[1]>.001 and r[4]>r[2] and r[5]>r[3]],key=lambda x:-x[1]);z=torch.tensor(rows,dtype=torch.float64)
 if len(rows)==0:return []
 keep=batched_nms(z[:,2:].contiguous(),z[:,1].contiguous(),z[:,0].long(),.70).tolist()[:100]
 return [rows[i] for i in keep]
def main():
 manifest=load(D/'seal-96.json');banks={}
 for fn,digest in manifest['rows'].items():
  fnpath=D/'blind'/(Path(fn).stem+'.json.gz');assert sha(fnpath)==digest;rows=load(fnpath)['pairs'];F=[];O=[];union=[]
  for cid,v,s,h,o in rows:
   f=[0,s,*h];F.append(f);union.append(f)
   if cid in MAP:
    ot=[MAP[cid],s,*o];O.append(ot);union.append(ot)
  banks[fn]={'F':nms(F),'O':nms(O),'T':nms(union)}
 save(D/'blind-native.json.gz',banks);save(D/'class-seal.json',{'prediction_sha':sha(D/'blind-native.json.gz'),'n':len(banks),'max100':True,'threshold':.001,'classwise_nms':.70,'raw_source':sha(D/'seal-96.json')})
if __name__=='__main__':main()
