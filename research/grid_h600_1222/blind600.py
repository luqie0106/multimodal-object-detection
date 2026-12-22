"""Run one pinned official Grid model, no Tensor/label access except RGB H600."""
from pathlib import Path
import importlib.util,os,sys,time,resource
H=Path.home();R=H/'projects/mmd';V=H/'.local/share/mmd-q-ssd-20261221';D=V/'astra-grid-h600-1222';B=V/'astra-grid-fresh64-1222';Z=V/'truncation-1222/gridrcnn'
sys.path.insert(0,str(V/'dot-pose-final-1222'));from freeze import sha,load,save
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and sys.executable.endswith('/envs/fusion/bin/python') and sorted(os.sched_getaffinity(0))==[4]
def guard(event,args):
 if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
 path=os.fsdecode(args[0]).replace(chr(92),'/').lower()
 if any(k in path for k in ('test1000','/labels/','truth.json','/annotations/','/c3r-20261214a/b.json')):
  raise PermissionError('blind H600 scoped identity and visible pixels only')
sys.addaudithook(guard)
def pin(f,h):assert sha(f)==h;return load(f)
def roster():
 spec=pin(R/'mmd_r38_r39_v16.json','9a80707eaff8d22007a1c7c0338c7a54c408504f4eabde336ce18b680d0bf986')
 p=R/spec['manifest']['path'];assert sha(p)==spec['manifest']['sha256']=='eff91a912bd953f812860ab6747b2c83f575b08ac9cb68e9f9a83ef32db771aa'
 dims=pin(R/spec['dimensions']['path'],'28af2194e8ac9171b8c2eac0cbd2aeb5442cb3280ea3662e7a4ea9656bf74188')
 names=[Path(x.replace(chr(92),'/')).name for x in p.read_text('utf-8-sig').splitlines() if x.strip()]
 assert len(set(names))==600 and {Path(n).stem for n in names}==set(dims)
 return [{'file_name':n,'id':j,'width':dims[Path(n).stem][0],'height':dims[Path(n).stem][1]} for j,n in enumerate(names)]
def earlier():
 p=B/'blind64.py';assert sha(p)=='f7e9f1ada74b383d0ab1cb7630651a3ff8ceebb984f465d855991f22002597ab'
 sp=importlib.util.spec_from_file_location('grid64_validated_dependencies',p);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
 return m
def launch():
 start=time.monotonic();cpu=time.process_time();ro=roster();assert (D/'donor.pth').resolve()==(Z/'donor.pth').resolve()
 save(D/'roster600.json',{'images':ro,'src':sha(Path(__file__)),'labels_read':False})
 if (D/'seal.json').is_file():raise RuntimeError('Native H600 already sealed; do not enter detector again')
 old={}
 for i,r in enumerate(ro):
  n=Path(r['file_name']).stem;p=D/'blind'/(n+'.json.gz')
  if not p.exists():break
  z=load(p);assert z['stem']==n and z['program']=='5731ed43bcd85dc45392821162be0ff71aa53e2e17ba6406df30fb0241e2f1c7' and z['donor']=='6cca822319ca28e7ca01e474e95ae41d188afc65ef44f8b6754bc7e8567de874';old[n]=sha(p)
 assert len(old)==len(list((D/'blind').glob('*.json.gz')))
 if old:save(D/('resumed-prefix-'+str(len(old))+'.json'),old)
 m=earlier().module();m.D=D
 class Fixed:
  cnt=0
  def __iter__(self):
   c=time.process_time();w=time.monotonic();type(self).cnt+=1
   for j,r in enumerate(ro):
    if self.cnt==1 and j and j%25==0:
     print({'nominal':j,'cpu_this_process':time.process_time()-c,'wall_this_process':time.monotonic()-w,'rss_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss},flush=True)
    yield r
 m.frames=lambda _:Fixed()
 m.extract()
 final=load(D/'seal.json');assert len(final)==600 and all(final[n]==h for n,h in old.items())
 save(D/'native-terminal.json',{'cpu_s':time.process_time()-cpu,'wall_s':time.monotonic()-start,'peak_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'resumed_prefix':len(old),'native_seal':sha(D/'seal.json'),'roster':sha(D/'roster600.json'),'labels_read':False,'wrapper_src':sha(Path(__file__)),'original_src':sha(Z/'code/native.py')})
 print(load(D/'native-terminal.json'),flush=True)
if __name__=='__main__':launch()
