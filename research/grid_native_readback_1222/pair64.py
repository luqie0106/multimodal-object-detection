"""Turn native already sealed O/T/peaks into matched O/T/S without any labels."""
from blind64 import *
import collections
start=time.monotonic();cpu=time.process_time()
m=module();ro,bs=membership();seed=load(D/'native-terminal.json')
assert sha(D/'seal.json')==seed['native_seal'] and sha(D/'blind64.py')==seed['wrapper_src']
ns=pin(D/'seal.json',seed['native_seal']);assert set(ns)=={Path(i['file_name']).stem for i in ro} and not set(ns)&set(bs)
gridcfg=m.Config.fromfile(str(m.U/'configs/grid_rcnn/grid-rcnn_r50_fpn_gn-head_2x_coco.py')).model.roi_head.grid_head
m.torch.set_num_threads(1);m.register_all_modules(init_default_scope=True)
grid=m.MODELS.build(gridcfg);grid.eval();m.cv2.setNumThreads(1)
def f(r,w,h):
 x,y,X,Y=r['xy'];return m.np.log(m.np.maximum([(X-x)*(Y-y)/(w*h),(X-x)/(Y-y+1e-12)],1e-8))
old=collections.defaultdict(list)
for n,k in bs.items():
 z=pin(Z/'blind'/(n+'.json.gz'),k);h,w=z['img_shape']
 for i,r in enumerate(z['rows']):old[r['cl']].append((n,i,r,f(r,w,h)))
paired={};diff=[]
with m.torch.inference_mode():
 for n,k in ns.items():
  z=pin(D/'blind'/(n+'.json.gz'),k);h,w=z['img_shape'];xy=[w,h,w,h];out=[]
  for r in z['rows']:
   a=dict(c=r['cl'],p=r['score'],O=(m.np.array(r['xy'])/xy).tolist(),T=(m.np.array(r['true'])/xy).tolist())
   if r['cl'] in old:
    vec=f(r,w,h);src,i,r0,source_vec=min(old[r['cl']],key=lambda u:(float(m.np.linalg.norm(u[3]-vec)),u[0],u[1]))
    assert r0['shape']==r['shape'];x=m.torch.tensor(r0['peaks'])[None];s=m.torch.tensor(r0['idx'])[None];q=m.torch.tensor(r['xy'])[None]
    s=m.restore_peak(x,s,r0['shape']);b=grid._predict_by_feat_single(s,q,dict(img_shape=(h,w)),rescale=False)[0].tolist()
    a['S']=(m.np.array(b)/xy).tolist();a['matched_distance']=float(m.np.linalg.norm(source_vec-vec))
   out.append(a)
  paired[n]=out
save(D/'matched64.json.gz',paired)
save(D/'paired-terminal.json',{'sha':sha(D/'matched64.json.gz'),'pair_src':sha(Path(__file__)),'native_terminal':sha(D/'native-terminal.json'),'b32_seal':sha(Z/'seal.json'),'n':len(paired),'labels_read':False,'cpu_s':time.process_time()-cpu,'wall_s':time.monotonic()-start,'peak_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
print(load(D/'paired-terminal.json'),flush=True)
