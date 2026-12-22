"""Frozen Grid-RCNN native B64 wrapper. Entire original detector reused without B labels."""
import os,sys,time,hashlib,resource,json,importlib.util
from pathlib import Path
H=Path.home();R=H/'projects/mmd';V=H/'.local/share/mmd-q-ssd-20261221';D=V/'astra-grid-fresh64-1222';Z=V/'truncation-1222/gridrcnn'
sys.path.insert(0,str(V/'dot-pose-final-1222'));from freeze import sha,load,save
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and sys.executable.endswith('/envs/fusion/bin/python') and sorted(os.sched_getaffinity(0))==[4]
def pin(p,h):assert sha(p)==h;return load(p)
def hashed(s):return hashlib.sha256(s.encode()).digest()
def membership():
 g=pin(R/'runs/val/mmd-r4a-scene-reviewed.json','2f81b0167c74afae5fb2ae193dafdd32b49ffa26d9dcd754158fdb5207e9deb2')['scene_groups']
 ids=pin(V/'d-thermal-r18-20261222/payload/b700-image-only.json','70a2549ff947def9cbf394133e3f1486e5d2bb3a8dfb0d9e4c25499ecd072e3b')['images']
 blocked=pin(Z/'seal.json','25f6af5740531d8f383652a16ff37a4f7aa214cc94ed704c354232359faee235')
 past={g[n] for n in blocked};assert len(past)==32
 scenes={}
 for i in ids:
  n=Path(i['file_name']).stem;s=g[n]
  if s not in past:scenes.setdefault(s,[]).append(i)
 assert len(scenes)==258
 ro=[min(scenes[s],key=lambda i:hashed('46:grid-counter:frame'+Path(i['file_name']).stem)) for s in sorted(scenes,key=lambda s:hashed('46:grid-counter:scene'+s))[:64]]
 assert len(ro)==len({g[Path(i['file_name']).stem] for i in ro})==64
 return ro,blocked
def module():
 path=Z/'code/native.py';assert sha(path)=='5731ed43bcd85dc45392821162be0ff71aa53e2e17ba6406df30fb0241e2f1c7'
 spec=importlib.util.spec_from_file_location('frozen_grid32_native',path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 roots=m.U/'mmdet/models/roi_heads'
 for n,d in {'mask_heads/grid_head.py':'7e46588c4ee41c552eb6a617acf600fe30964a3e3c665c6637fa7dcc02bc7dea','grid_roi_head.py':'5a388bdd2f5c526166da5357fd4bdfab8dfd622d06bf46ebe8f40a7a9258dc35','standard_roi_head.py':'4ab8cc6ac1999d97875b6f890e3881b4046f8cdba42fd928e3e07180296e699d'}.items():assert sha(roots/n)==d
 import inspect
 assert Path(inspect.getfile(m.StandardRoIHead)).resolve()==(roots/'standard_roi_head.py').resolve()
 assert sha(m.U/'configs/grid_rcnn/grid-rcnn_r50_fpn_gn-head_2x_coco.py')=='e0d01c657941397d4b65de6095b7db07b46e6241af2a5467590f9b1e7e0e78ed'
 return m
def run():
 start=time.monotonic();cpu=time.process_time();ro,blocked=membership();save(D/'roster64.json',{'images':ro,'b32_seal':sha(Z/'seal.json'),'wrapper_src':sha(Path(__file__)),'labels_read':False})
 assert not (D/'seal.json').exists() and not list((D/'blind').glob('*.json.gz'))
 assert (D/'donor.pth').resolve()==(Z/'donor.pth').resolve()
 m=module();m.D=D
 def feed(_):
  c=time.process_time();w=time.monotonic()
  for j,r in enumerate(ro):
   if j==8:
    book={(Path(v['file_name']).stem):sha(D/'blind'/(Path(v['file_name']).stem+'.json.gz')) for v in ro[:8]}
    dt=time.process_time()-c;mem=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    save(D/'prefix8.json',{'hashes':book,'cpu_s':dt,'wall_s':time.monotonic()-w,'peak_KiB':mem,'actual_first8':True,'ROSTER':sha(D/'roster64.json')})
    if dt*8>360 or mem>3*1024*1024:raise RuntimeError('Current fixed B64 projected CPU cost or real available RAM does not fit; preserve blind8; no scientific result')
   yield r
 # Exact original extract iterates roster twice in same function. Provide reusable view.
 class Fixed:
  def __iter__(self):
   if not (D/'prefix8.json').exists():yield from feed(32)
   else:yield from ro
 m.frames=lambda _:Fixed()
 m.extract()
 ss=load(D/'seal.json');pref=load(D/'prefix8.json');assert len(ss)==64 and all(ss[n]==h for n,h in pref['hashes'].items())
 save(D/'native-terminal.json',{'native_seal':sha(D/'seal.json'),'native_src':sha(Z/'code/native.py'),'wrapper_src':sha(Path(__file__)),'cpu_s':time.process_time()-cpu,'wall_s':time.monotonic()-start,'peak_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'weight':m.SHA,'n':64,'labels_read':False})
 print(load(D/'native-terminal.json'),flush=True)
if __name__=='__main__':run()
