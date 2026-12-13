"""ECDet Full50 cached native postprocessor rows -> same ECDet H600 deployment filtering."""
import sys,os,gzip,json,time,hashlib
from pathlib import Path
t=time.monotonic()
R=Path.cwd()
O=Path(__file__).resolve().parent
F=R/'runs/research/ecdet_x_migration_20261209/formal-scripts-07'
src=R/'runs/production/full-inference-20261213a/ECDetFull/candidates.json.gz'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
assert os.environ['CUDA_VISIBLE_DEVICES']==''
assert sha(F/'export_final_h600.py')=='65fe90f4d86f53f38b14126f71d2909528ddea6b77c97ba281da8339d10b7d5e'
assert sha(F/'ecdet_adapter.py')=='3f9b4b2bdaecb624041c4bdaae47bd84720e56397d80d6cc49cf31f17c9fa3a7'
assert sha(src)=='e7e366ae306a447a2053df772b18c6a7264decd4ee097cc22dc0fe83b20e00b4'
sys.path.insert(0,str(F))
from export_final_h600 import nms_top100,CONF_FLOOR,NMS_IOU
import torch, torchvision
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
with gzip.open(src,'rt') as f: raw=json.load(f)
assert len(raw)==1000 and CONF_FLOOR==.001 and NMS_IOU==.7
kept={s:nms_top100([r for r in rows if r[5]>=CONF_FLOOR],torch) for s,rows in raw.items()}
assert all(len(b)<=100 for b in kept.values()) and not torch.cuda.is_initialized()
out=O/'ecdet-member.json.gz'
out.write_bytes(gzip.compress(json.dumps(kept,allow_nan=False).encode(),compresslevel=1,mtime=0))
report=dict(raw_sha256=sha(src),member_sha256=sha(out),export_sha256=sha(F/'export_final_h600.py'),
 adapter_sha256=sha(F/'ecdet_adapter.py'),images=len(kept),native_rows=sum(map(len,raw.values())),
 floor=CONF_FLOOR,rows_after_floor=sum(r[5]>=CONF_FLOOR for rows in raw.values() for r in rows),class_aware_nms=NMS_IOU,
 top100_rows=sum(map(len,kept.values())),torch=torch.__version__,torchvision=torchvision.__version__,
 device="cpu",cuda_initialized=False,wall_s=time.monotonic()-t,exit_code=0)
(O/'member.json').write_text(json.dumps(report,indent=1)+'\n')
print(report)
