"""Frozen anchor and IR-Bag production identities."""
import hashlib,json
from pathlib import Path

SOURCE=Path(__file__).resolve().parent
ROOT=Path.cwd().resolve();RUN=SOURCE.parent
ARM=RUN.name.split("-")[1].upper()
assert ARM in ("T","R"),ARM
ID="irbag-r-realhs-20261217a-recovery"
PRIOR=ROOT/"runs/production/irbag-r-realhs-20261217a"
assert ARM=="R"
SLOT="IRBag-C3-"+ARM
APPROVAL="Sentinel_90f67c4314d88191a20b5ccfa6ae42c3"
DESIGN="fda3833e5392a7b71995e08215dc7c71155235f9"
LEFT=json.loads((SOURCE/'inputs.json').read_text())
CONTRACTS=json.loads((SOURCE/'sam-contracts.json').read_text())
OLD_S0=LEFT['s0_sha'];ANCHOR=LEFT['zip_sha']
LIM=dict(cpu_s=3000.,wall_s=2100.,det_gpu_s=615.,gpu_total_s=954.404698124039,
         memory=10<<30,reserved=int(4.8*2**30),disk=2<<30)
RR=ROOT/'runs/research'
RF=RR/'rf2-full-exploratory-20261216c-after-dense/F'
RF_NEW='284d34ff8decded48fc0533a6f10ea4a7ef38896e8e17a17327bf899a5248305'
RF_OLD='f1d0f8c670a4825e13f2067d25211e366d5c93a37361db57e5353635a7f5bb56'
RF_OLD_CAND='5c52933009e2570ebdccd0d3719ebf8387618f706ed8de8fe2fc5fde00332267'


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
