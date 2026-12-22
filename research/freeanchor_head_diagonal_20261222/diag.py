"""Actual #351 H600 original native self-decode witness; no GT, fitting or new pool."""
import sys,os,time,json,hashlib,gzip,resource
from pathlib import Path
R=Path.home()/'projects/mmd';D=Path.home()/'.local/share/mmd-q-ssd-20261221/truncation-1222/freeanchor'
X=D.parent.parent/'freeanchor-head-cross-1222'
p0=D/'code/train.py';p1=D/'code/cold.py';p2=D/'formal-e3/train/step-2100.pt';p3=D/'formal-e3/out/export-complete.json'
M=R/'runs/research/astra-r9-solov2-r50-native-mask-h600-20261221a/h600-images.tsv'
pins={p0:'4828c7a8792254a5b8f3a086f47da3df741be696f23544957ffd582c9eaa5e99',p1:'baf52fc54802a060827d17d6e5b02b31acdea594d49c849630486a0a5af4b8fb',
p2:'f5bed8c7aabbe59d922483ca91846954d43ef3b0e4981e9f11c7e631e9607983',p3:'3f0c6908948cf8edf784d7bfd815fc27c61803f0ba67eb75e92202401b06bc81',
M:'29e19737efd1f8e7098f60062e8a6b5ab7d7f2c9ce02ec3c4cbfafe952720616'}
def sh(b):return hashlib.sha256(b).hexdigest()
def sha(p):return sh(Path(p).read_bytes())
def put(p,v):
 t=p.with_suffix('.pending')
 with t.open('x') as f:json.dump(v,f,sort_keys=True,allow_nan=False);f.flush();os.fsync(f.fileno())
 os.link(t,p);t.unlink()
def audit(ev,a):
 if ev=='open' and isinstance(a[0],(str,bytes,os.PathLike)):
  p=os.fsdecode(a[0]).lower()
  if 'test1000' in p or Path(p).name in {'h600-gt.json','gt.json','truth.json.gz','labels.json'}:raise PermissionError('label or Test forbidden')
sys.addaudithook(audit)
def parity(np,a,b):
 a=np.asarray(a,dtype=np.float64).reshape(-1,6);b=np.asarray(b,dtype=np.float64).reshape(-1,6)
 out=dict(cpu_rows=len(a),gpu_rows=len(b),bitwise_ordered=bool(np.array_equal(a,b)),same_class_sequence=False,pass_bounds=False)
 if len(a)!=len(b):return out
 score=float(np.max(abs(a[:,1]-b[:,1]),initial=0.0));xy=float(np.max(abs(a[:,2:]-b[:,2:]),initial=0.0))
 cl=bool(np.array_equal(a[:,0],b[:,0]))
 out.update(same_class_sequence=cl,max_ordered_score_error=score,max_ordered_xyxy_pixels=xy,pass_bounds=cl and score<=1e-4 and xy<=.05);return out
def run():
 assert Path.cwd()==R and os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.nice(0)>=19
 assert not (X/'diag-result.json').exists()
 for p,v in pins.items():assert sha(p)==v,p
 sys.path.insert(0,str(p0.parent))
 import train as T
 torch,np=T.torch,T.np
 assert not torch.cuda.is_initialized()
 torch.set_num_threads(1);T.cv2.setNumThreads(1)
 begin=time.monotonic()
 original=[v.split('\t') for v in M.read_text().splitlines()]
 assert len(original)==600
 take=sorted(original,key=lambda v:sh(('46:freeanchor-diagonal:'+v[0]).encode()))[:12]
 put(X/'sample-before-cpu.json',dict(selection='12 stems lowest sha(46:freeanchor-diagonal:stem); no labels',order=[sh(v[0].encode()) for v in take],
    code=sha(Path(__file__)),refs={p.name:h for p,h in pins.items()},tolerance=dict(original_rows_equal=True,ordered_cls_equal=True,score_abs=1e-4,xyxy_pixels_abs=.05)))
 m=T.boot().cpu();z=T.read(p2);assert z['step']==2100
 models={}
 for arm in ('H','S','T'):
  q=T.Output(m.bbox_head);q.load_state_dict(z['banks'][arm]['ema'],strict=True);q.eval().requires_grad_(False);models[arm]=q
 assert len({tuple(sorted((k,tuple(t.shape)) for k,t in m.state_dict().items())) for m in models.values()})==1
 arms={k:T.pars(m) for k,m in models.items()}
 outs=[];rpx=0
 for st,path,w,h,ih in take:
  assert sha(path)==ih
  old_path=D/'formal-e3/out'/(st+'.json.gz')
  old=json.loads(gzip.decompress(old_path.read_bytes()))
  assert old['stem']==st and old['input_sha']==ih and old['checkpoint_sha']==pins[p2]
  with torch.inference_mode():
   f,s=T.encode(m,T.prepare([dict(id=-1,file_name=path,width=int(w),height=int(h))],{},'cpu'))
   sizes=[tuple(v.shape[-2:]) for v in f[0]]
   pri=m.bbox_head.prior_generator.grid_priors(sizes,device='cpu')
   ppin=sh(b''.join(q.cpu().contiguous().numpy().tobytes() for q in pri))
   results={}
   for name,q in models.items():
    a,b=q(*f)
    assert len(a)==len(b)==len(pri)==5
    for c,d,p in zip(a,b,pri):
     assert c.shape[-2:]==d.shape[-2:] and c.shape[1]//12==d.shape[1]//4
     assert len(p)==c.shape[-2]*c.shape[-1]*c.shape[1]//12
    cpu=T.native(m.bbox_head,q,f,s)[0]
    results[name]=parity(np,cpu,old['arms']['O' if name=='H' else name])
   outs.append(dict(stem_hash=sh(st.encode()),image_hash=ih,old_export_sha=sha(old_path),grid_shapes=sizes,anchor_count=sum(map(len,pri)),anchor_byte_sha=ppin,arms=results))
  print(len(outs),sum(t['pass_bounds'] for t in results.values()),flush=True)
 d={k:dict(pass_count=sum(a['arms'][k]['pass_bounds'] for a in outs),strict_exact=sum(a['arms'][k]['bitwise_ordered'] for a in outs),
     count_mismatch=sum(a['arms'][k]['cpu_rows']!=a['arms'][k]['gpu_rows'] for a in outs),
     max_score_error=max((a['arms'][k].get('max_ordered_score_error',0) for a in outs),default=0),
     max_pixel_error=max((a['arms'][k].get('max_ordered_xyxy_pixels',0) for a in outs),default=0)) for k in arms}
 ok=all(x['pass_count']==len(take) for x in d.values())
 res=dict(outcome='PASS_FREEANCHOR_NATIVE_DIAGONAL' if ok else 'CROSS_BLOCKED_BY_NATIVE_DIAGONAL',summary=d,rows=outs,
        sample_sha=sha(X/'sample-before-cpu.json'),tensor_arch_identical=True,ema_weight_lineage=arms,cross_executed=False,labels_read=False,
        cpu_only=True,wall_s=time.monotonic()-begin,peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 put(X/'diag-result.json',res);print(json.dumps({k:d[k] for k in arms}),flush=True)
if __name__=='__main__':run()
