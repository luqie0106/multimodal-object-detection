"""CPU structural integration using explicit official pretrained weights, not a performance experiment.

Run after R24 worker prepare --smoke-data with a local RGB data_root. Uses tiny subsets
of real records; full H600 identity is separately checked without changing coordinates.
"""
import argparse
from pathlib import Path
import shutil
import time

import torch

from r24_data import read, save, sha, unpack, write_predictions
from r24_model import extract
from r24_refine import infer_case, metric_record, score_case, snapshot, train_case


def main():
    ap=argparse.ArgumentParser();ap.add_argument("--config",required=True);ap.add_argument("--output",required=True)
    args=ap.parse_args();root=Path(args.output);root.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    cfg=read(args.config);original=Path(cfg["cache_root"])/"smoke-data"
    manifest=read(original/"manifest.json");tiny=Path(cfg["cache_root"])/("tiny-data-"+root.name)
    train=[s for s in manifest["train"] if manifest["partition"][s]=="train"][:2]
    val=[s for s in manifest["train"] if manifest["partition"][s]=="val"][:2]
    holdout=manifest["holdout"][:2]
    small=dict(manifest,train=train+val,holdout=holdout)
    for s in train+val+holdout:
        rows=read(original/"records"/(s+".json"))[:2]
        save(tiny/"records"/(s+".json"),rows)
    base={s:unpack(read(original/"baseline.json.gz"))[s][:2] for s in holdout}
    truth={s:unpack(read(original/"truth.json.gz"))[s] for s in holdout}
    write_predictions(tiny/"baseline.json.gz",base);write_predictions(tiny/"truth.json.gz",truth)
    small["record_sha256"]={s:sha(tiny/"records"/(s+".json")) for s in train+val+holdout}
    small["baseline_sha256"]=sha(tiny/"baseline.json.gz")
    save(tiny/"manifest.json",small);small["data_root"]=str(tiny)
    source=snapshot(root,Path(args.config))
    cfg=dict(cfg,batch_size=2)
    results={};start=time.monotonic()
    for arch in ("A","B"):
        cache=extract(cfg,arch,tiny,"cpu")
        case=root/"cases"/f"{arch}-GI-s23";case.mkdir(parents=True,exist_ok=True)
        tr=train_case(cfg,arch,"GI",23,cache,small,case,"cpu",smoke=True)
        assert sum(r["updates"] for r in tr["history"])>=100
        # Completed training must be reused, with no repeated optimizer updates.
        h=sha(case/"model.pt")
        assert train_case(cfg,arch,"GI",23,cache,small,case,"cpu",smoke=True)==tr
        assert sha(case/"model.pt")==h
        infer_case(cfg,arch,"GI",23,cache,small,case,"cpu")
        results[arch]=score_case(cfg,tiny,case,source,arch,"GI",23)
    # Separate full canonical V10 identity acceptance; no detector or coordinate Oracle.
    copy=root/"full_identity.json.gz";shutil.copy2(cfg["reference"],copy)
    assert sha(copy)==cfg["reference_sha256"]
    from r24_data import V10_MAP
    index=read(cfg["asset_index"])
    fulltruth=unpack(read(index["h600"]["truth"]["path"])["truth"])
    metrics=metric_record(fulltruth,unpack(read(copy)))
    assert abs(metrics["mAP50-95"]-V10_MAP)<1e-12
    save(root/"cpu_smoke.json",dict(exit_code=0,seconds=time.monotonic()-start,
        fixture="Official ImageNet1K V1 frozen ResNet18; tiny real RGB/records; structural only; no visual performance claims",
        backbone_sha256=sha(cfg["weight_path"]),
        full_identity_sha256=sha(copy),full_identity_metrics=metrics,
        cases={k:dict(weight_sha256=v["train"]["weight_sha256"],prediction_sha256=v["prediction_sha256"],updates=sum(r["updates"] for r in v["train"]["history"])) for k,v in results.items()}))
    print(root/"cpu_smoke.json")


if __name__=="__main__":main()
