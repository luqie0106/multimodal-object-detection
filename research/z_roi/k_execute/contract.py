"""Single frozen K mature pull-in; no Test1000 assets are addressable here."""
from pathlib import Path
import gzip,hashlib,json,sys

ROOT=Path.cwd().resolve();SRC=Path(__file__).resolve().parent;JOB=SRC.parent
RR=ROOT/'runs/research'
ID='z-roi-k-mature-20261216a'
APPROVAL='Sentinel_959371660c20819185e88b683ef38b20'
PROTOCOL='40e8bfd9816641c59f1b5eabe0ca715da23047d0'
LIMIT=dict(cpu_s=720.,wall_s=900.,gpu_s=240.,memory=8<<30,reserved=4<<30,disk=int(.65*2**30))
FA=RR/'ecdet_x_migration_20261209/formal-final-20261209a'
Q=RR/'native-q-20261216a'
B_SRC=RR/'z-roi-b700-20261216a-cpu-score/source'
FWD_SRC=RR/'z-roi-b700-20261216a-resume/source'
H2=RR/'r22-r-h2-20261215'
EC=FA.parent
UP=EC/'source-guarded-04/ecdetseg'
CFG=EC/'config-overlay-03/ecdet/ecdet_x_tx_1024_mmd_formal.yml'
RGB=ROOT/'datasets/Train2000/visible'
ANN=ROOT/'runs/data/mmd-r11-coco/val.json';TRAIN=ANN.with_name('train.json')
F=FA/'final_export/final_ema_h600_raw_top300.json'
R=ROOT/'runs/val/mmd-r12-rf-native/job-20261128-210723/result/candidates.json.gz'
D=ROOT/'runs/ops/r28-jobs/mmd-r28-x-1024-cpu3/managed/final/candidates.json.gz'
CK=FA/'final.pth'
CPU=ROOT/'runs/ops/r45-production-20261207/prodenv/bin/python'
GPU=ROOT/'.r45-envs/ltdetr/bin/python'
PROTECTED={
 F:'ce201580dae3ba6c176811f4306c4f6ba2fb4e6d74d5b40ba21dcc9121e19dc0',
 R:'afc2e94e017b341907d0b561b46605389bbadae357856c92a29abfc5b83af895',
 D:'130487c7593187563636cb9f7ebc6505fad82c10c9a620e40c8d42c2631e57b3',
 CK:'3359122db844dfe45df396a72304b51831f56e6c7722b888bd6e5a176f0ece4b',
 ANN:'0c57974a0a4e56f102a8da8deffcb10e99875bccddc73449291139133ade304d',
 TRAIN:'c5447da8e96a149a91bf7fd6007258b99fa7ba01e26193ce26f785dd50b1c694',
 CFG:'463f51b9594cc0219f8716073aa8e43952607d4ef0b70699556942928fd779f0',
 H2/'scores.npz':'67fed542aa220ef7ee0524a3f39e70f55be4268a9b07d408d1eadd1efa906bd2',
 H2/'result.json':'ddad7d916450472341883f21a59957d47496ac23ebe2b6b7d9028dfab892c543',
 H2/'source/h1/transfer.py':'b20932032d96755252c4d1c0e5e1424fbae7015c8d3779d21c7edc17c0d6bec1',
 UP/'engine/edgecrafter/decoder.py':'78e196166407f6cd5086913291d8c7533c420a6eae1252bf038ef6fa1b170eef',
 UP/'engine/edgecrafter/utils.py':'aaffe0ef73e9f335b77b6d5ccf3d5f06975b657551563de39dc9cfb797168929',
 ROOT/'runs/val/mmd-r4a-scene-reviewed.json':'2f81b0167c74afae5fb2ae193dafdd32b49ffa26d9dcd754158fdb5207e9deb2',
}


def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()


def stamp(p):
 q=p.stat();return [q.st_dev,q.st_ino,q.st_size,q.st_mtime_ns]


def read(p):
 with (gzip.open if p.suffix=='.gz' else open)(p,'rt') as f:return json.load(f)


def write(p,x):
 q=p.with_suffix('.tmp')
 with (gzip.open(q,'wt',compresslevel=1) if p.suffix=='.gz' else q.open('w')) as f:
  json.dump(x,f,allow_nan=False,separators=(',',':') if p.suffix=='.gz' else None,
            indent=None if p.suffix=='.gz' else 2);f.write('\n')
 q.replace(p)


def published_b_source(path,ready):
 m=read(ready)['files_sha256'];assert sha(path)==m[path.name]
 return path


def get_upstream_score():
 import importlib.util
 p=published_b_source(B_SRC/'score.py',B_SRC/'ready.json')
 spec=importlib.util.spec_from_file_location('zroi_b_frozen_score',p)
 obj=importlib.util.module_from_spec(spec)
 # B score resolves its old common helper via its original path.
 sys.path.insert(0,str(B_SRC))
 spec.loader.exec_module(obj)
 return obj
