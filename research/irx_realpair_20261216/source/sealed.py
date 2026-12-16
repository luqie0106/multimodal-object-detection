"""Compact production identities; no model/data import before scheduler release."""
import hashlib
import json
from pathlib import Path

SOURCE=Path(__file__).resolve().parent
ROOT=Path.cwd()
RUN=SOURCE.parent
SLOT="P13-swap3-IRX-realpair"
LEFT, RIGHT=json.loads((SOURCE/'inputs.json').read_text())
OLD_S0=LEFT['s0_sha']
ANCHOR=LEFT['zip_sha']
CONTRACTS=json.loads((SOURCE/'sam-contracts.json').read_text())

def sha(p):
    with p.open('rb') as f:
        h=hashlib.sha256()
        for chunk in iter(lambda:f.read(1<<20),b''): h.update(chunk)
        return h.hexdigest()

def atomic(path, data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)

def input_record(contract):
    path=ROOT/contract['detector']/'report.json'
    assert sha(path)==contract['report_sha256'], "Real detector report identity"
    actual=json.loads(path.read_text())
    for k in ("split","ir_mode","images","rows_total","checkpoint_sha256","train_split","ema_used","ema_updates",
              "identity_sha256","candidate_contract","labels_read","exit_code","candidate_sha256","row_format"):
        assert actual[k]==contract[k],f"Real asset {k}"
    assert actual["ir_mode"]=="real" and actual["labels_read"] is False and actual["ema_used"] is True
    return contract
