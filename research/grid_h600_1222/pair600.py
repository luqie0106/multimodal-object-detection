"""Read the sealed H600 O/T/peaks and development B32 S donor, still blind."""
from blind600 import *
import collections
start=time.monotonic();cpu=time.process_time()
m=earlier().module();bs=pin(Z/'seal.json','25f6af5740531d8f383652a16ff37a4f7aa214cc94ed704c354232359faee235');seed=load(D/'native-terminal.json')
assert sha(D/'seal.json')==seed['native_seal'] and sha(D/'blind600.py')==seed['wrapper_src']
ns=pin(D/'seal.json',seed['native_seal']);ro=roster();assert len(ns)==600 and set(ns)=={Path(x['file_name']).stem for x in ro} and not set(ns)&set(bs)
gridcfg=m.Config.fromfile(str(m.U/'configs/grid_rcnn/grid-rcnn_r50_fpn_gn-head_2x_coco.py')).model.roi_head.grid_head
m.torch.set_num_threads(1);m.register_all_modules(init_default_scope=True)
grid=m.MODELS.build(gridcfg);grid.eval();m.cv2.setNumThreads(1)
sys.path.insert(0,str(R));import e05_competition_eval as E
def f(r,w,h):
 x,y,X,Y=r['xy'];return m.np.log(m.np.maximum([(X-x)*(Y-y)/(w*h),(X-x)/(Y-y+1e-12)],1e-8))
old=collections.defaultdict(list)
for n,k in bs.items():
 z=pin(Z/'blind'/(n+'.json.gz'),k);h,w=z['img_shape']
 for i,r in enumerate(z['rows']):old[r['cl']].append((n,i,r,f(r,w,h)))
banks={a:{} for a in 'OTS'};trace={};counts=collections.Counter()
with m.torch.inference_mode():
 for n,k in ns.items():
  z=pin(D/'blind'/(n+'.json.gz'),k);h,w=z['img_shape'];xy=[w,h,w,h];out=[]
  each={a:[] for a in banks}
  for j,r in enumerate(z['rows']):
   counts['native_seats']+=1;a=dict(O=r['xy'],T=r['true'])
   if r['cl'] not in old:
    counts['no_S']+=1;out.append({'native_index':j,'status':'missing_S'});continue
   vec=f(r,w,h);src,i,r0,source_vec=min(old[r['cl']],key=lambda u:(float(m.np.linalg.norm(u[3]-vec)),u[0],u[1]))
   assert r0['shape']==r['shape'];x=m.torch.tensor(r0['peaks'])[None];s=m.torch.tensor(r0['idx'])[None];q=m.torch.tensor(r['xy'])[None]
   a['S']=grid._predict_by_feat_single(m.restore_peak(x,s,r0['shape']),q,dict(img_shape=(h,w)),rescale=False)[0].tolist()
   b={}
   for arm,v in a.items():
    l,t,rgt,bt=(m.np.array(v)/xy).tolist();q=E.Box(r['cl'],((l+rgt)/2,(t+bt)/2,rgt-l,bt-t),r['score'])
    if not E.valid_box(q):counts[arm+'_invalid']+=1
    else:b[arm]=q
   out.append({'native_index':j,'S_donor':[src,i],'S_distance':float(m.np.linalg.norm(source_vec-vec)),'eligible':sorted(b)})
   if len(b)!=3:counts['invalid_any']+=1;continue
   for arm,q in b.items():each[arm].append([q.category,*q.xywh,q.confidence])
  for arm in banks:banks[arm][n]=each[arm]
  trace[n]=out
counts['paired_seats']=sum(map(len,banks['T'].values()))
assert counts['paired_seats']==counts['native_seats']-counts['no_S']-counts['invalid_any']
save(D/'matched600-trace.json.gz',trace)
arms={}
for a,bank in banks.items():
 p=D/(a+'.json.gz');save(p,bank);arms[a]={'sha256':sha(p),'rows':sum(map(len,bank.values())),'nonempty':sum(map(bool,bank.values()))}
save(D/'sealed.json',dict(arms=arms,images=600,labels_read=False,source_native=seed['native_seal'],native_terminal=sha(D/'native-terminal.json'),pair_src=sha(Path(__file__)),pair_trace=sha(D/'matched600-trace.json.gz'),counts=dict(counts),cpu_s=time.process_time()-cpu,wall_s=time.monotonic()-start,peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
print(arms,counts,sha(D/'sealed.json'),flush=True)
