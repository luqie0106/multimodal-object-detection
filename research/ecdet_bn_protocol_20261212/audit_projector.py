"""Replay LR/decay assignment over actual receipt parameter names. No torch, weights or train.
Usage: audit_projector.py UPSTREAM_X_YML DEPLOYED_MMD_BASE_TRAIN_YML FINAL50_RECEIPT FULL50_RECEIPT.
Pinned upstream get_optim_params matches re.findall on named_parameters; only its
non-overlapping explicit groups and AdamW default are reproduced here.
"""
import hashlib
import json
import re
import sys
from pathlib import Path

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read_optimizer(p):
    text = p.read_text()
    block = text.split("\noptimizer:\n", 1)[1]
    block = re.split(r"\n(?=\S)", block, maxsplit=1)[0]
    defaults = dict((k, float(v)) for k, v in re.findall(
        r"^  (lr|weight_decay):\s*([\d.e+-]+)\s*$", block, re.M))
    groups = []
    for row in re.split(r"(?m)^    -(?: |$)", block)[1:]:
        pattern = re.search(r"params:\s*'([^']+)'", row)[1]
        values = dict((k, float(v)) for k, v in re.findall(
            r"^ {6}(lr|weight_decay):\s*([\d.e+-]+)\s*$", row, re.M))
        groups.append((pattern, defaults | values))
    return defaults, groups

def lookup(name, cfg):
    default, groups = cfg
    hits = [v for p,v in groups if re.findall(p, name)]
    if len(hits) > 1:
        raise ValueError(f"ambiguous group for {name}")
    return hits[0] if hits else default

o, m, *receipts = map(Path, sys.argv[1:])
old = read_optimizer(m)
official = read_optimizer(o)
draft = (old[0], [(p.replace(".*backbone", r"^backbone\.(?!projector\.)"),v) if i<4 else (p,v)
                  for i,(p,v) in enumerate(old[1])])
ans = {"official_source_commit": "d8752b75c9beaecfcdd0e5cd207bae3b6946ae23",
       "official_x_config_sha256": sha(o), "mmd_base_config_sha256": sha(m),
       "future_not_applied_regex": [p for p,_ in draft[1]], "runs": {}}
for tag, path in zip(("train1400_final50","train2000_full50"),receipts, strict=True):
    rec = json.loads(path.read_text())["attempts"][-1]
    audit = rec["initialization"]["optimizer_group_audit"]
    recorded = {n:{"lr":g["lr"], "weight_decay":g["weight_decay"]}
                for g in audit["groups"] for n in g["parameter_names"]}
    if len(recorded)!=sum(len(g["parameter_names"]) for g in audit["groups"]):
        raise ValueError("duplicate recorded parameter")
    changed, params = [], {}
    for n,v in recorded.items():
        if lookup(n,old)!=v:
            raise ValueError(f"MMD regex replay != receipt {n}")
        future=lookup(n,draft)
        if future != v:
            changed.append(n)
        if n.startswith("backbone.projector."):
            params[n]={"recorded_mmd":v,"official":lookup(n,official),"future_not_applied":future}
    assert set(changed)==set(params) and len(params)==9
    assert all(p["official"]["lr"]==5e-4 and p["recorded_mmd"]["lr"]==2.5e-6
               and p["future_not_applied"]["lr"]==5e-5 for p in params.values())
    assert all(p["recorded_mmd"]["weight_decay"]==p["future_not_applied"]["weight_decay"]
               ==p["official"]["weight_decay"] for p in params.values())
    ans["runs"][tag]={"receipt_sha256":sha(path),
        "actual_config_sha256":rec["config_sha256"],"final_checkpoint_sha256":rec["final_checkpoint_sha256"],
        "names_reproduced":len(recorded),"duration_seconds":rec["duration_seconds"],
        "loop_counts":rec["loop_summary"]["guard_counts_this_attempt"],
        "initial_lr_by_group":rec["loop_summary"]["first_optimizer_calls"][0]["lr_by_group"],
        "changed_tensors_in_future_not_applied":len(changed),"projector":params}
print(json.dumps(ans, indent=2))
