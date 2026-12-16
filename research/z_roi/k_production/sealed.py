"""Frozen K production identities. Read actual prediction payloads only in authorized service."""
import hashlib,json
from pathlib import Path

SOURCE=Path(__file__).resolve().parent
ROOT=Path.cwd().resolve();RUN=SOURCE.parent
ID="k-ecdet1400-realhs-20261216a-receipt-resume"
FIRST_ID="k-ecdet1400-realhs-20261216a"
FIRST_SOURCE="e36bc624a5b67acdd0817b1373b2e894c94f7ef7"
FIRST_COMPLETE_SHA="743ee3078c1c346d3ba2300d54b873507e3742c57e763602384a70cbd2924322"
# Conservative debit for the read-only identity diagnosis and any control/transfer overhead.
DIAG_CPU=15.0
DIAG_WALL=30.0
SLOT="P13-swap3-ECDet1400-K"
DESIGN="f84c70fd7ecd1d78e6f2a13a15d420e61bdab7cf"
APPROVAL="Sentinel_6c91bd04d5788191b618df6bdc874f97"
LEFT=json.loads((SOURCE/'inputs.json').read_text())
CONTRACTS=json.loads((SOURCE/'sam-contracts.json').read_text())
OLD_S0=LEFT['s0_sha'];ANCHOR=LEFT['zip_sha']
LIM=dict(cpu_s=1680.,wall_s=2280.,k_gpu_s=240.,sam_gpu_s=600.,gpu_total_s=840.,
         memory=8<<30,reserved=int(4.6*2**30),disk=2<<30)
RR=ROOT/'runs/research'
FWD=RR/'z-roi-b700-20261216a-resume/source'
EC=RR/'ecdet_x_migration_20261209'
CK=EC/'formal-final-20261209a/final.pth'
UP=EC/'source-guarded-04/ecdetseg'
CFG=EC/'config-overlay-03/ecdet/ecdet_x_tx_1024_mmd_formal.yml'
CACHE=ROOT/'runs/ops/ecdet-production-20261210/export-01'
TEST=ROOT/'datasets/Test1000'
TEST_ID=ROOT/'runs/data/mmd-test1000-identity/identity.json'
DONOR=dict(checkpoint_sha256='3359122db844dfe45df396a72304b51831f56e6c7722b888bd6e5a176f0ece4b',
           candidate_sha256='d2c333c21cc0d7aee238f0470e01fd03d8ce13a5c78dff19651891c85114b1b4',
           config_sha256='463f51b9594cc0219f8716073aa8e43952607d4ef0b70699556942928fd779f0',
           adapter_sha256='3f9b4b2bdaecb624041c4bdaae47bd84720e56397d80d6cc49cf31f17c9fa3a7',
           source_sha256='b0dfdd481877d82d40dcb0fab0fe8b576a06aecf64c4d4e3faf20f603d31cd7e')


def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for chunk in iter(lambda:f.read(1<<20),b''): h.update(chunk)
 return h.hexdigest()


def read(p): return json.loads(p.read_text())


def atomic(p,d):
 x=p.with_suffix('.tmp')
 x.write_text(json.dumps(d,allow_nan=False,indent=2)+'\n')
 x.replace(p)


def stamp(p):
 s=p.stat();return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns]


def input_record(contract):
 path=ROOT/contract['detector']/'report.json'
 assert sha(path)==contract['report_sha256'], "Real detector report identity"
 actual=read(path)
 for k in ("split","ir_mode","images","rows_total","checkpoint_sha256","train_split","ema_used","ema_updates",
           "identity_sha256","candidate_contract","labels_read","exit_code","candidate_sha256","row_format"):
  assert actual[k]==contract[k],f"Real asset {k}"
 assert actual["ir_mode"]=="real" and not actual["labels_read"] and actual["ema_used"]
 return contract


def verify_donor():
 p=CACHE/'report.json';x=read(p)
 assert all(x[k]==v for k,v in DONOR.items())
 assert x['checkpoint_path']==str(CK) and sha(CK)==DONOR['checkpoint_sha256'] and sha(CFG)==DONOR['config_sha256']
 assert x['candidate_sha256']==sha(CACHE/'candidates.json.gz') and x['identity_sha256']==sha(TEST_ID)==CONTRACTS['identity_sha']
 assert x['split']=='Test1000' and (x['images'],x['rows_total'],x['ema_updates'],x['last_epoch'])==(1000,299978,35000,49)
 assert x['ema_used'] is True and x['labels_read'] is False and x['exit_code']==0
 assert x['candidate_contract']==dict(precision="BF16 autocast forward, FP32 postprocess",
       input_size=[1024,1024],topk=300,nms=False,coordinates="clipped-original-normalized-cxcywh",color="RGB")
 return x
