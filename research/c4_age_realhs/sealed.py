"""Frozen C4-AGE production identities. Read actual prediction payloads only in authorized service."""
import hashlib,json
from pathlib import Path

SOURCE=Path(__file__).resolve().parent
ROOT=Path.cwd().resolve();RUN=SOURCE.parent
ID="c4-age-realhs-20261216a"
SLOT="P13-swap3-C4-AGE-HS"
DESIGN="b1d6bae"
APPROVAL="Sentinel_1ac19527b1988191b6b26486ee810ca2"
LEFT=json.loads((SOURCE/'inputs.json').read_text())
CONTRACTS=json.loads((SOURCE/'sam-contracts.json').read_text())
OLD_S0=LEFT['s0_sha'];ANCHOR=LEFT['zip_sha']
LIM=dict(cpu_s=1920.,wall_s=2640.,det_gpu_s=240.,sam_gpu_s=600.,gpu_total_s=840.,
         memory=8<<30,reserved=int(4.6*2**30),disk=1610612736)
RR=ROOT/'runs/research'
TEST=ROOT/'datasets/Test1000'
TEST_ID=ROOT/'runs/data/mmd-test1000-identity/identity.json'
AGE=RR/'ema1212'
BETA=1.8735581066304299
SOURCE_C4=ROOT/'runs/ops/r43-production/source/DEIM'
C4_FREEZE=ROOT/'runs/ops/r43-production/freeze.json'
C4_CONFIG=ROOT/'runs/incoming/r43-c4/train/effective_config.yml'
C4_OLD100=ROOT/'runs/archive/autodl-teammate/r39-runs/c4-rgb1024'
C4_OLD120=ROOT/'runs/archive/autodl-teammate/c4-final120-77f7fd4/train'
E100='ce9127da2f044c1d6c0602391f1267d1abe604c5b0be99f141c9cb838175d12c'
E120='4279eb974e510d806a704ef55af8593a88a037a8d2402db9624007ce995e7fda'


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
