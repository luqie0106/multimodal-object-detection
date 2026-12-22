"""H600 CPU-only, same native 640 single-view protocol as B96. No labels loaded."""
import hashlib,json,os,sys,gzip,time,math,resource
from pathlib import Path
H=Path.home();ROOT=H/'projects/mmd';D=H/'.local/share/mmd-q-ssd-20261221/dot-visdrone-native-1222';OUT=D/'official';END='VISDRONE_MMD_H600_CPU';ID='VISDRONE_MMD_H600_CPU_ONLY'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(gzip.decompress(p.read_bytes()) if p.suffix=='.gz' else p.read_bytes())
def pub(p,x):
 b=json.dumps(x,separators=(',',':'),allow_nan=False).encode();b=gzip.compress(b,1,mtime=0) if p.suffix=='.gz' else b
 if p.exists():assert read(p)==x;return
 tmp=p.with_name(p.name+'.'+str(os.getpid())+'.part')
 with tmp.open('xb') as f:f.write(b);f.flush();os.fsync(f.fileno())
 os.link(tmp,p);tmp.unlink()
def names(n,f,h):
 p=ROOT/'.e02-split'/f;assert sha(p)==h;s=[a.strip().replace(chr(92),'/') for a in p.read_text('utf-8-sig').splitlines() if a.strip()];assert all('/datasets/Train2000/visible/' in v for v in s);axis=[Path(v).name for v in s];assert len(axis)==n==len(set([Path(v).stem for v in axis]));return axis
def inputs():
 axis=names(600,'multimodal_val_30.txt','eff91a912bd953f812860ab6747b2c83f575b08ac9cb68e9f9a83ef32db771aa')
 assert not set(axis)&set(names(1400,'multimodal_train_70.txt','096e357be43225c1edbc58f7c416571bcbf6f1308baa623392261af446b602e9'))
 a=read(D/'before-labels.json');assert sha(D/'before-labels.json')==read(D/'independent-result.json')['before_labels_sha']=='b327747ab51d8d5327ba7ebc2eb350940a5654acf56f25d14791ec418641f340';return axis,a
def worker(start,end):
 from native_runtime3 import make,select,MODELS,paddle,np,cv2
 axis,a=inputs();assert start%10==0 and end%10==0 and 0<=start<end<=600
 models={};ids={}
 for k in ('V','C'):models[k],ids[k]=make(k)
 assert ids==a['model'];t=time.monotonic();last=start
 for i in range(start,end,10):
  names=axis[i:i+10];p=OUT/f'{i:03}.json.gz';chunk={};keys=[Path(z).stem for z in names]
  if p.exists():
   z=read(p);assert list(z)==keys and all(set(v)=={'V','VR','C'} for v in z.values());continue
  with paddle.no_grad():
   for name,key in zip(names,keys):
    im=cv2.imread(str(ROOT/'datasets/Train2000/visible'/name));assert im is not None
    x=cv2.cvtColor(cv2.resize(im,(640,640),interpolation=cv2.INTER_CUBIC),cv2.COLOR_BGR2RGB).astype('float32')/255
    x=(x-np.array([.485,.456,.406],'f'))/np.array([.229,.224,.225],'f');x=paddle.to_tensor(x.transpose(2,0,1)[None].copy());store={}
    for k in ('V','C'):
     b,s=models[k](x);B,S=b.numpy(),s.numpy();assert B.shape==(8400,4) and S.shape==(MODELS[k][2],8400) and np.isfinite(B).all() and np.isfinite(S).all()
     store[k]=select(B,S,MODELS[k][3])
     if k=='V':store['VR']=select(B,S,{j:c for j,c in MODELS[k][3].items() if c!=11})
     if i==0 and key==keys[0] and not (OUT/(k+'-first-h600-raw.npz')).exists():
      q=OUT/(k+'-first-h600-raw.tmp');np.savez_compressed(str(q),boxes=B,scores=S);os.link(str(q)+'.npz',OUT/(k+'-first-h600-raw.npz'));Path(str(q)+'.npz').unlink()
    chunk[key]=store
  pub(p,chunk);last=i+10;print(last,'/',end,round(time.monotonic()-t,2),flush=True)
 pub(OUT/f'worker-{start}.json',{'start':start,'end':end,'labels_read':False,'cpu_s':time.process_time(),'worker_wall_s':time.monotonic()-t,'rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'model':ids})
def verify():
 import numpy as np
 axis,a=inputs();allrows={k:{} for k in ('V','C','VR')};parts={};first=None
 for i in range(0,600,10):
  p=OUT/f'{i:03}.json.gz';z=read(p);assert list(z)==[Path(n).stem for n in axis[i:i+10]];parts[p.name]=sha(p)
  for s,r in z.items():
   if first is None:first=r
   assert set(r)==set(allrows)
   for k,rs in r.items():
    assert len(rs)<=300 and rs==sorted(rs,key=lambda x:(-x[5],*x[:5]))
    assert all(len(x)==6 and x[0] in ((0,5,6,11) if k=='V' else (0,5,6)) and all(math.isfinite(n) for n in x) and 0<x[3]<=1.00001 and 0<x[4]<=1.00001 and .000999<=x[5]<=1 and 0<=x[1]<=1 and 0<=x[2]<=1 for x in rs)
    allrows[k][s]=rs
 # Independent NumPy box decoder, not model writer or its postprocessor; verified real H600 frame
 from textwrap import dedent
 import ast
 src=(D/'independent.py').read_text();fn=next(n for n in ast.parse(src).body if isinstance(n,ast.FunctionDef) and n.name=='decode')
 ns={'np':np};exec(compile(ast.Module(body=[fn],type_ignores=[]),'pinned_numpy_readback','exec'),ns)
 for k,mp in [('V',{0:0,1:0,2:5,3:6,6:11}),('C',{0:0,1:5,2:6}),('VR',{0:0,1:0,2:5,3:6})]:
  v=ns['decode'](np.load(OUT/(k[0]+'-first-h600-raw.npz'),allow_pickle=False),mp);assert np.allclose(v,first[k],rtol=0,atol=1e-7)
 for k,rows in allrows.items():pub(OUT/(k+'.json.gz'),rows)
 receipt={'outcome':END,'images':600,'views':'id_single','labels_read':False,'training':False,'gpu':False,'manifest_sha256':'eff91a912bd953f812860ab6747b2c83f575b08ac9cb68e9f9a83ef32db771aa','models':{k:v['weight_sha'] for k,v in a['model'].items()},'chunks':parts,'native_sha256':{k:sha(OUT/(k+'.json.gz')) for k in allrows},'rows':{k:sum(map(len,d.values())) for k,d in allrows.items()},'independent_first_rows':{k:len(v) for k,v in first.items()}}
 pub(OUT/'independent-native.json',receipt);pub(OUT/'h600-complete.json',{**receipt,'native_readback_sha256':sha(OUT/'independent-native.json')})
if __name__=='__main__':
 assert Path(sys.executable)==H/'miniconda3/envs/fusion/bin/python' and Path.cwd()==ROOT and os.getenv('CUDA_VISIBLE_DEVICES')==''
 OUT.mkdir(exist_ok=True)
 if sys.argv[1]=='verify':verify()
 else:worker(int(sys.argv[1]),int(sys.argv[2]))
