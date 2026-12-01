"""R24 local research pipeline. Every case is trained, inferred and scored before the next case.

Public commands never download weights or run a detector. Windows execution belongs to Claude.
"""
import argparse
import ast
from collections import Counter
from functools import lru_cache
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import traceback

from r24_data import MODES, V10_MAP, packed, prediction_bytes, read, save, sha, unpack, write_predictions


def snapshot(root, config_path):
    """Copy actual local transitive Python modules before starting children; resume retains every revision."""
    files, pending = set(), [Path(n) for n in ("r24_refine.py", "r24_data.py", "r24_model.py", "r23_claude_oracle.py", "r14_astra_research.py", "r15_score.py", "r4b_evaluate.py", "r9_validate_cpu.py")]
    while pending:
        p = pending.pop()
        if p in files or not p.is_file():
            continue
        files.add(p)
        tree = ast.parse(p.read_text(encoding="utf-8-sig"))
        names = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names += [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names += [node.module] + [node.module + "." + a.name for a in node.names]
        for n in names:
            q = Path(*n.split("."))
            for candidate in (q.with_suffix(".py"), q / "__init__.py"):
                if candidate.is_file():
                    pending.append(candidate)
    # Preserve package code/config too where legacy helper imports touch the local package.
    for folder in ("ultralytics", "r9_cpu"):
        files.update(p for p in Path(folder).rglob("*") if p.is_file() and p.suffix in (".py", ".yaml", ".yml"))
    files.update(Path(n) for n in ("run_mmd_r24_windows.ps1", "r5a_windows_process.ps1", "mmd_r20_v10.json", "docs/MMD_R14_assets.json") if Path(n).is_file())
    hashes = {p.as_posix():sha(p) for p in sorted(files)}
    import hashlib
    revision = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    dst = root / "source" / revision[:16]
    if not dst.exists():
        for p in sorted(files):
            target = dst/p; target.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(p, target)
        save(dst/"source_manifest.json", dict(sha256=revision, files=hashes))
        shutil.copy2(config_path, dst/"frozen_config.json")
    return dst.resolve()


def validate_config(cfg):
    if cfg["schema"] != "mmd-r24-v1" or cfg["options"] != 9 or cfg["synthetic_pool"] != 12:
        raise ValueError("Unexpected frozen R24 schema/budget")
    if cfg["backbone"] != "resnet18" or cfg["crop_size"] != 224 or cfg["negative_fraction"] != .25:
        raise ValueError("Core experiment hypothesis changed")
    if cfg["residual_bound"] != .1 or cfg["residual_k"] != .5:
        raise ValueError("R24-B fixed residual contract changed")
    if "test1000" in json.dumps(cfg).lower():
        raise ValueError("Test data outside R24 scope")


def dependency_identity():
    names = ("torch", "torchvision", "numpy", "Pillow", "ensemble-boxes", "scikit-learn", "scipy", "filelock")
    return dict(python=sys.version, executable=sys.executable, platform=platform.platform(),
                packages={n:importlib.metadata.version(n) for n in names})


def runtime_sources():
    import r24_data
    import r24_model
    return {Path(p).name:sha(p) for p in (__file__,r24_data.__file__,r24_model.__file__)}


class FeatureRows:
    """Memory-mapped immutable per-image shards; no dataset or feature tensor must fit GPU RAM."""
    def __init__(self, cache, manifest, partition, mode, seed):
        import numpy as np
        from r24_data import shuffle_donors
        self.cache, self.mode = Path(cache), mode
        stems = manifest["holdout"] if partition == "holdout" else [s for s in manifest["train"] if manifest["partition"][s] == partition]
        self.keys, self.descriptors = [], []
        for stem in stems:
            data = self.shard(stem)
            self.keys.extend((stem, i) for i in range(len(data["geo"])))
            self.descriptors.extend(data["descriptors"])
        if not self.keys:
            raise ValueError(f"Empty feature partition: {partition}")
        self.donors, self.expanded = (shuffle_donors(self.descriptors, seed) if mode == "GI-shuffle" else (list(range(len(self.keys))), 0))
        self.donor_sha256 = __import__("hashlib").sha256(np.asarray(self.donors, dtype=np.int64).tobytes()).hexdigest()

    @lru_cache(maxsize=32)
    def shard(self, stem):
        import torch
        return torch.load(str(self.cache/(stem+".pt")), map_location="cpu", weights_only=False, mmap=True)

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, index):
        stem, row = self.keys[index]
        data = self.shard(stem)
        result = {k:data[k][row] for k in ("geo", "options", "mask", "target", "positive", "quality")}
        donor, j = self.keys[self.donors[index]]
        result["visual"] = self.shard(donor)["visual"][j]
        return result


def batches(dataset, batch_size, device, seed=None):
    import torch
    import numpy as np
    # Image-major shuffling avoids repeated PNG or shard materialization; donors remain partition-local.
    order = np.arange(len(dataset))
    if seed is not None:
        np.random.default_rng(seed).shuffle(order)
    for start in range(0, len(order), batch_size):
        rows = [dataset[int(i)] for i in order[start:start+batch_size]]
        yield {k:torch.stack([r[k] for r in rows]).to(device) for k in rows[0]}


def resources(device):
    import torch
    if device.startswith("cuda"):
        torch.cuda.synchronize()
        return dict(peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                    gpu_name=torch.cuda.get_device_name(), cuda_runtime=torch.version.cuda)
    return dict(peak_allocated_bytes=0, peak_reserved_bytes=0, gpu_name=None, cuda_runtime=torch.version.cuda)


def train_case(cfg, arch, mode, seed, cache, manifest, case, device, smoke=False):
    import numpy as np
    import torch
    from r24_model import Head, atomic_torch, load_torch, loss
    if (case/"train.json").exists():
        report = read(case/"train.json")
        assert sha(case/"model.pt") == report["weight_sha256"]
        if "data_sha256" in report:
            assert report["data_sha256"]==sha(Path(manifest["data_root"])/"manifest.json")
            assert report["feature_index_sha256"]==sha(Path(cache)/"index.json")
        return report
    torch.manual_seed(seed); np.random.seed(seed)
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(seed)
    model = Head(arch, mode).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    train = FeatureRows(cache, manifest, "train", mode, cfg["seed"])
    val = FeatureRows(cache, manifest, "val", mode, cfg["seed"])
    start_epoch, best, history, elapsed = 0, float("inf"), [], 0.
    checkpoint = case/"last.pt"
    if checkpoint.exists():
        state = load_torch(checkpoint, device)
        assert (state["arch"],state["mode"],state["seed"],state["config"]) == (arch,mode,seed,cfg)
        assert state["data_sha256"]==sha(Path(manifest["data_root"])/"manifest.json")
        assert state["feature_index_sha256"]==sha(Path(cache)/"index.json")
        model.load_state_dict(state["model"]); optimizer.load_state_dict(state["optimizer"])
        start_epoch, best, history, elapsed = state["epoch"], state["best"], state["history"], state["elapsed_seconds"]
    begin = time.monotonic()
    epochs = 2 if smoke else cfg["epochs"]
    for epoch in range(start_epoch, epochs):
        torch.manual_seed(seed+epoch)
        model.train(); train_sum, count, updates = 0., 0, 0
        # A Smoke must exercise >=100 updates over two epochs; cycle fixed training rows if needed.
        repeat = max(1, (50*cfg["batch_size"]+len(train)-1)//len(train)) if smoke else 1
        for turn in range(repeat):
            for batch in batches(train, cfg["batch_size"], device, seed+epoch*100+turn):
                optimizer.zero_grad(set_to_none=True)
                value = loss(model, batch, cfg)
                if not torch.isfinite(value):
                    raise FloatingPointError("Nonfinite R24 head loss")
                value.backward()
                if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                    raise FloatingPointError("Nonfinite R24 head gradient")
                optimizer.step(); train_sum += float(value)*len(batch["geo"]); count += len(batch["geo"]); updates += 1
        model.eval(); val_sum, n = 0., 0
        with torch.no_grad():
            for batch in batches(val, cfg["batch_size"], device):
                v = loss(model, batch, cfg)
                val_sum += float(v)*len(batch["geo"]); n += len(batch["geo"])
        val_loss = val_sum/n
        history.append(dict(epoch=epoch+1, train_loss=train_sum/count, val_loss=val_loss, updates=updates))
        print(json.dumps(history[-1]), flush=True)
        if val_loss < best:
            best = val_loss
            atomic_torch(case/"model.pt", dict(model=model.state_dict(), arch=arch, mode=mode, seed=seed, config=cfg, epoch=epoch+1,
                                              source_files=runtime_sources(),data_sha256=sha(Path(manifest["data_root"])/"manifest.json")))
        state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), epoch=epoch+1, best=best, history=history,
                     elapsed_seconds=elapsed+time.monotonic()-begin, config=cfg, arch=arch, mode=mode, seed=seed,source_files=runtime_sources(),
                     data_sha256=sha(Path(manifest["data_root"])/"manifest.json"),feature_index_sha256=sha(Path(cache)/"index.json"))
        atomic_torch(checkpoint, state)
        # Reload actual checkpoint during Smoke; validates optimizer/model lifecycle, no framework callback recursion.
        if smoke:
            restored = load_torch(checkpoint, device)
            model.load_state_dict(restored["model"]); optimizer.load_state_dict(restored["optimizer"])
        if resources(device)["peak_reserved_bytes"] > cfg["reserved_gib_limit"] * 1024**3:
            raise RuntimeError("Reserved VRAM limit exceeded; lower runtime batch and repeat Smoke before formal execution")
    report = dict(arch=arch, mode=mode, seed=seed, elapsed_seconds=elapsed+time.monotonic()-begin,
                  history=history, weight_sha256=sha(case/"model.pt"), selection="lowest Train1400 internal scene-val loss; no full refit",
                  train_groups=len(train), val_groups=len(val),source_files=runtime_sources(),dependencies=dependency_identity(),
                  data_sha256=sha(Path(manifest["data_root"])/"manifest.json"),feature_index_sha256=sha(Path(cache)/"index.json"),shuffle=dict(train_sha256=train.donor_sha256,val_sha256=val.donor_sha256,
                  train_expanded=train.expanded,val_expanded=val.expanded), resources=resources(device), exit_code=0)
    save(case/"train.json", report)
    return report


def infer_case(cfg, arch, mode, seed, cache, manifest, case, device):
    import numpy as np
    import torch
    from e05_competition_eval import Box, valid_box
    from r24_model import Head, load_torch, refine
    if (case/"inference.json").exists():
        record = read(case/"inference.json")
        assert sha(case/"predictions.json.gz") == record["prediction_sha256"]
        return record
    dataset = FeatureRows(cache, manifest, "holdout", mode, cfg["seed"])
    head = Head(arch, mode).to(device)
    head.load_state_dict(load_torch(case/"model.pt", device)["model"]); head.eval()
    base = unpack(read(Path(manifest["data_root"])/"baseline.json.gz"))
    pred = {s:[] for s in base}; diagnostics = Counter(); begin=time.monotonic(); cursor=0
    for batch in batches(dataset, cfg["batch_size"], device):
        xy, stats = refine(head, batch["visual"], batch["geo"], batch["options"], batch["mask"], cfg)
        diagnostics.update(stats)
        for coords in xy.cpu().double().numpy():
            stem,j = dataset.keys[cursor]; cursor+=1; original=base[stem][j]
            # Preserve exact original coordinate representation whenever selected geometry is identity.
            if np.array_equal(coords.astype(np.float32), np.asarray(original.xyxy,dtype=np.float32)):
                b=original
            else:
                x1,y1,x2,y2=map(float,coords)
                b=Box(original.category,((x1+x2)/2,(y1+y2)/2,x2-x1,y2-y1),original.confidence)
                if not valid_box(b):
                    b=original; diagnostics["invalid"]+=1
            pred[stem].append(b)
    for s in base:
        assert len(pred[s]) == len(base[s])
        assert [(b.category,b.confidence) for b in pred[s]] == [(b.category,b.confidence) for b in base[s]]
    write_predictions(case/"predictions.json.gz",pred)
    report=dict(elapsed_seconds=time.monotonic()-begin,prediction_sha256=sha(case/"predictions.json.gz"),
                diagnostics=dict(diagnostics),shuffle_sha256=dataset.donor_sha256,shuffle_expanded=dataset.expanded,
                resources=resources(device),source_files=runtime_sources(),dependencies=dependency_identity(),exit_code=0)
    save(case/"inference.json",report)
    return report


def metric_record(truth, pred):
    from e05_competition_eval import score_competition
    sc=score_competition(truth,pred)
    return dict(sc,AP50=sc["mAP50"],AP90=sc["by_iou"]["0.90"],AP95=sc["by_iou"]["0.95"])


def coordinate_diagnostics(truth, base, pred, dims):
    import numpy as np
    from r9_cpu.util import iou_matrix
    groups={}; totals=Counter()
    for s in base:
        for old,new in zip(base[s],pred[s]):
            gt=[g for g in truth[s] if g.category==old.category]
            size=np.sqrt(old.xywh[2]*dims[s][0]*old.xywh[3]*dims[s][1])
            key="small" if size<32 else "medium" if size<96 else "large"
            row=groups.setdefault(key,Counter());row["boxes"]+=1
            changed=old.xywh!=new.xywh;totals["changed"]+=int(changed)
            if not gt: totals["background_changed"]+=int(changed);continue
            gx=np.asarray([g.xyxy for g in gt]);q=iou_matrix(np.asarray([old.xyxy]),gx)[0]
            j=int(q.argmax());before=float(q[j]);after=float(iou_matrix(np.asarray([new.xyxy]),gx[j:j+1])[0,0])
            if before<.5: totals["weak_or_wrong_changed"]+=int(changed)
            row["iou_gain_sum"]+=after-before;row["improved"]+=int(after>before);row["worsened"]+=int(after<before)
            for threshold in (.5,.75,.9,.95):
                row[f"before_{threshold}"]+=int(before>=threshold);row[f"after_{threshold}"]+=int(after>=threshold)
    return dict(totals=dict(totals),by_predicted_size={k:dict(v) for k,v in groups.items()},
                note="Diagnostic binding uses original same-class GT only after inference; independent coverage is not AP")


def score_case(cfg, data_root, case, source, arch, mode, seed):
    if (case/"result.json").exists():
        completed=read(case/"result.json")
        assert sha(case/"predictions.json.gz")==completed["prediction_sha256"]
        if completed["train"]: assert sha(case/"model.pt")==completed["train"]["weight_sha256"]
        return completed
    manifest=read(data_root/"manifest.json")
    start=time.monotonic()
    truth=unpack(read(data_root/"truth.json.gz")); pred=unpack(read(case/"predictions.json.gz"))
    score=metric_record(truth,pred); base=metric_record(truth,unpack(read(data_root/"baseline.json.gz")))
    keys=("mAP50-95","AP50","AP75","AP90","AP95")
    delta={k:100*(score[k]-base[k]) for k in keys}
    class_delta={k:100*(score["per_class"][k]["AP50-95"]-base["per_class"][k]["AP50-95"]) for k in base["per_class"]}
    class_metrics={}
    for category in base["per_class"]:
        actual,reference=score["per_class"][category],base["per_class"][category]
        class_metrics[category]={k:100*(actual[k]-reference[k]) for k in ("AP50-95","AP50","AP75")}
        class_metrics[category]["by_iou"]={k:100*(actual["by_iou"][k]-reference["by_iou"][k]) for k in actual["by_iou"]}
    result=dict(experiment_id=case.name,arch=arch,mode=mode,seed=seed,config=cfg,
                source=read(source/"source_manifest.json"),dependencies=dependency_identity(),
                data_manifest_sha256=sha(data_root/"manifest.json"), prediction_sha256=sha(case/"predictions.json.gz"),
                metrics=score,baseline_metrics=base,delta_pp=delta,per_class_delta_pp=class_delta,per_class_metric_delta_pp=class_metrics,
                coordinate_diagnostics=coordinate_diagnostics(truth,unpack(read(data_root/"baseline.json.gz")),pred,manifest["dims"]),
                scoring_seconds=time.monotonic()-start,train=read(case/"train.json") if (case/"train.json").exists() else None,
                inference=read(case/"inference.json") if (case/"inference.json").exists() else None,exit_code=0,
                paths=dict(predictions=str(case/"predictions.json.gz"),weights=str(case/"model.pt") if mode!="Identity" else None,
                           stdout=str(case/"active_logs.json")))
    save(case/"score.json",score)
    save(case/"result.json",result)  # Completion marker: next model is forbidden until this atomic write.
    return result


def final_statistics(cfg, root, data_root, arch, seed):
    import numpy as np
    from r4b_evaluate import rank_diagnostics, scene_resamples
    from r9_validate_cpu import weighted_metrics
    manifest=read(data_root/"manifest.json"); stems=manifest["holdout"]
    truth=unpack(read(data_root/"truth.json.gz")); blocks={}
    for i,s in enumerate(stems): blocks.setdefault(manifest["scenes"][s],[]).append(i)
    large=sorted(blocks,key=lambda k:(-len(blocks[k]),str(k)))[:8]
    omissions=[]
    for k in large:
        w=np.ones(len(stems),int);w[blocks[k]]=0;omissions.append(w)
    draws=[np.ones(len(stems),int),*scene_resamples([blocks[k] for k in sorted(blocks)],len(stems),cfg["bootstrap_repetitions"]),*omissions]
    tab={}; results={}
    for mode in ("Identity",*MODES):
        case=root/"cases"/f"{arch}-{mode}-s{seed}"
        if not (case/"result.json").exists(): raise RuntimeError(f"Unscored case blocks matrix completion: {case}")
        results[mode]=read(case/"result.json")
        pred=unpack(read(case/"predictions.json.gz"))
        rank,counts,_=rank_diagnostics(truth,pred,manifest["dims"])
        tab[mode]=weighted_metrics(rank,counts,draws)
    comparisons={}
    for left,right in (("GI","Identity"),("GI","G"),("GI","GI-shuffle"),("I","Identity")):
        dd=100*(tab[left]-tab[right]); samples=dd[1:1+cfg["bootstrap_repetitions"],0];low,high=np.quantile(samples,[.025,.975])
        comparisons[f"{left}-{right}"]=dict(point_pp=dd[0].tolist(),ci95_mAP_pp=[float(low),float(high)],positive_fraction=float((samples>0).mean()),
                                             ci95_pp={k:np.quantile(dd[1:1+cfg["bootstrap_repetitions"],j],[.025,.975]).tolist()
                                                       for j,k in enumerate(("mAP50-95","AP50","AP75","AP90","AP95"))},
                                             omit_largest_scenes_pp=dict(zip(large,dd[1+cfg["bootstrap_repetitions"]:,0].tolist())))
    main=comparisons["GI-Identity"]; visual=comparisons["GI-GI-shuffle"]; geo=comparisons["GI-G"]
    ap50=results["GI"]["delta_pp"]["AP50"]
    concentration_flags=[]
    if sum(v>0 for v in results["GI"]["per_class_delta_pp"].values())<=1: concentration_flags.append("positive_in_at_most_one_class")
    if min(main["omit_largest_scenes_pp"].values(),default=0)<=0: concentration_flags.append("nonpositive_after_large_scene_omission")
    if any(main["ci95_pp"][k][1]<0 for k in ("AP90","AP95")): concentration_flags.append("systematic_high_IoU_degradation")
    passed=(main["point_pp"][0]>=.30 and main["ci95_mAP_pp"][0]>0 and visual["ci95_mAP_pp"][0]>0 and geo["point_pp"][0]>0 and ap50>=-.20 and not concentration_flags)
    decision="eligible_fixed_seed_confirmation_not_production" if passed else "not_admitted"
    report=dict(arch=arch,seed=seed,comparisons=comparisons,decision=decision,eligible_confirm=passed,concentration_flags=concentration_flags,
                eligible_B=(arch=="A" and not passed and (manifest["budget_oracle"]["summed_iou_gain_retained"]<.8 or
                            (visual["ci95_mAP_pp"][0]>0 and main["point_pp"][0]>0))),
                budget_oracle=manifest["budget_oracle"],
                per_class_delta_pp=results["GI"]["per_class_delta_pp"],data_manifest_sha256=sha(data_root/"manifest.json"),
                note="Conditional fixed-output intervals; historical H600 selection remains. Scene/class concentration requires review before admission.")
    save(root/"statistics.json",report)
    return report


def confirmation_statistics(cfg, data_root, case):
    import numpy as np
    from r4b_evaluate import rank_diagnostics, scene_resamples
    from r9_validate_cpu import weighted_metrics
    manifest=read(data_root/"manifest.json");stems=manifest["holdout"];blocks={}
    for i,s in enumerate(stems): blocks.setdefault(manifest["scenes"][s],[]).append(i)
    draws=[np.ones(len(stems),int),*scene_resamples([blocks[k] for k in sorted(blocks)],len(stems),cfg["bootstrap_repetitions"])]
    truth=unpack(read(data_root/"truth.json.gz"));values=[]
    for path in (data_root/"baseline.json.gz",case/"predictions.json.gz"):
        pred=unpack(read(path));rank,counts,_=rank_diagnostics(truth,pred,manifest["dims"])
        values.append(weighted_metrics(rank,counts,draws))
    dd=100*(values[1]-values[0]);lo,hi=np.quantile(dd[1:,0],[.025,.975])
    return dict(point_pp=dd[0].tolist(),ci95_mAP_pp=[float(lo),float(hi)],positive_fraction=float((dd[1:,0]>0).mean()))


def child_stage(args, cfg):
    data_root=Path(cfg["cache_root"])/("smoke-data" if args.smoke_data else "data")
    if args.stage=="prepare":
        from r24_data import prepare
        prepare(cfg,args.smoke_data); return
    import torch
    torch.set_num_threads(4)
    if args.device=="cuda" and args.stage in ("extract","case") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; no silent CPU fallback")
    if args.stage=="extract":
        from r24_model import extract
        cache=extract(cfg,args.arch,data_root,args.device)
        save(Path(args.output)/("smoke-features.json" if args.smoke_data else "features.json"),dict(path=str(cache),index_sha256=sha(cache/"index.json"),resources=resources(args.device)))
        return
    manifest=read(data_root/"manifest.json"); manifest["data_root"]=str(data_root)
    root=Path(args.output); case=root/"cases"/f"{args.arch}-{args.mode}-s{args.seed}"
    case.mkdir(parents=True,exist_ok=True)
    feature_record=root/("smoke-features.json" if args.smoke_data else "features.json")
    if args.stage=="case":
        if args.mode=="Identity":
            source=data_root/"baseline.json.gz"
            target=case/"predictions.json.gz"; shutil.copy2(source,target)
            assert sha(target)==manifest["baseline_sha256"]
        else:
            cache=Path(read(feature_record)["path"])
            train_case(cfg,args.arch,args.mode,args.seed,cache,manifest,case,args.device,args.smoke_data)
            infer_case(cfg,args.arch,args.mode,args.seed,cache,manifest,case,args.device)
        score_case(cfg,data_root,case,Path(args.source),args.arch,args.mode,args.seed)
    elif args.stage=="finalize":
        final_statistics(cfg,root,data_root,args.arch,cfg["seed"])


def progress(root, cfg, arch):
    rows=[]
    for p in sorted((root/"cases").glob("*/result.json")):
        result=read(p)
        case=p.parent
        exports=[str(q).replace('\\','/') for q in sorted(case.iterdir()) if q.is_file() and q.name!="last.pt"]
        if (case/"active_logs.json").exists():
            attempt=Path(read(case/"active_logs.json")["attempt"])
            exports.extend(str(q).replace('\\','/') for q in sorted(attempt.iterdir()) if q.is_file())
        rows.append(dict(experiment_id=result["experiment_id"],mode=result["mode"],seed=result["seed"],exports=exports,
                         delta_pp=result["delta_pp"],metrics={k:result["metrics"][k] for k in ("mAP50-95","AP50","AP75","AP90","AP95")},
                         result_path=str(p).replace('\\','/'),weight_sha256=result["train"]["weight_sha256"] if result["train"] else None,
                         prediction_sha256=result["prediction_sha256"]))
    index=dict(arch=arch,config=cfg,completed=rows,updated_utc=time.time())
    save(root/"progress.json",index)
    lines=["# R24 incremental results", "", "| Experiment | mAP50–95 % | Δ pp |", "|---|---:|---:|"]
    lines.extend(f"| {r['experiment_id']} | {100*r['metrics']['mAP50-95']:.6f} | {r['delta_pp']['mAP50-95']:+.6f} |" for r in rows)
    summary_tmp=root/"summary.md.tmp"
    summary_tmp.write_text("\n".join(lines)+"\n",encoding="utf-8")
    os.replace(summary_tmp,root/"summary.md")
    return index


def launch_stage(root, source, config_path, args, stage, mode=None, smoke=False, seed=None, bucket=None):
    """Direct file redirection, append-only attempts, charged wall/GPU-residency budget, no pipes/progress streaming."""
    cfg=read(config_path); bucket=bucket or ("smoke" if smoke and args.arch=="A" else args.arch)
    attempts=root/"attempts"; attempts.mkdir(parents=True,exist_ok=True)
    attempt=attempts/(time.strftime("%Y%m%d-%H%M%S")+"-"+stage+"-"+(mode or "shared")+"-"+str(time.time_ns()%1000000))
    attempt.mkdir()
    command=[sys.executable,str(source/"r24_refine.py"),"worker","--stage",stage,"--config",str(config_path),
             "--output",str(root),"--arch",args.arch,"--device",args.device,"--source",str(source),"--seed",str(seed or cfg["seed"])]
    if mode: command += ["--mode",mode]
    if smoke: command += ["--smoke-data"]
    is_gpu=args.device=="cuda" and stage in ("extract","case") and mode!="Identity"
    limit=(dict(gpu_seconds=cfg["budgets"]["smoke_gpu_seconds"],wall_seconds=cfg["budgets"]["smoke_gpu_seconds"]) if bucket=="smoke" else cfg["budgets"][bucket])
    charged=[]
    for p in Path(args.output).rglob("process.json"):
        r=read(p)
        if r.get("bucket")==bucket: charged.append(r)
    prior_wall=sum(r.get("elapsed_seconds",time.time()-r["started_utc"]) for r in charged)
    prior_gpu=sum(r.get("elapsed_seconds",time.time()-r["started_utc"]) for r in charged if r["gpu_residency_charge"])
    prior_smoke=sum(r.get("elapsed_seconds",time.time()-r["started_utc"]) for r in charged if r.get("smoke"))
    if prior_wall>=limit["wall_seconds"] or (is_gpu and prior_gpu>=limit["gpu_seconds"]):
        raise RuntimeError(f"{bucket} budget exhausted before {stage}; no next model started")
    if smoke and prior_smoke>=cfg["budgets"]["smoke_gpu_seconds"]:
        raise RuntimeError("Smoke budget exhausted; no next stage started")
    record=dict(command=command,bucket=bucket,smoke=smoke,gpu_residency_charge=is_gpu,started_utc=time.time(),stage=stage,mode=mode,exit_code=None)
    save(attempt/"process.json",record)
    if mode:
        case=root/"cases"/f"{args.arch}-{mode}-s{seed or cfg['seed']}";case.mkdir(parents=True,exist_ok=True)
        save(case/"active_logs.json",dict(attempt=str(attempt),stdout=str(attempt/"stdout.log"),stderr=str(attempt/"stderr.log"),source=str(source)))
    env=os.environ.copy();env["PYTHONUTF8"]="1";env["OMP_NUM_THREADS"]="4";env["MKL_NUM_THREADS"]="4"
    env["PYTHONPATH"]=str(source)
    if stage in ("prepare","finalize") or args.device=="cpu": env["CUDA_VISIBLE_DEVICES"]="-1"
    started=time.monotonic();reason=None
    with open(attempt/"stdout.log","wb") as out,open(attempt/"stderr.log","wb") as err:
        process=subprocess.Popen(command,stdout=out,stderr=err,env=env)
        record["pid"]=process.pid;save(attempt/"process.json",record)
        try:
            while process.poll() is None:
                elapsed=time.monotonic()-started
                if (prior_wall+elapsed>limit["wall_seconds"] or (is_gpu and prior_gpu+elapsed>limit["gpu_seconds"]) or
                    (smoke and prior_smoke+elapsed>cfg["budgets"]["smoke_gpu_seconds"])):
                    reason="budget_exceeded";process.terminate()
                    try: process.wait(timeout=10)
                    except subprocess.TimeoutExpired: process.kill();process.wait()
                    break
                time.sleep(1)
        finally:
            if process.poll() is None:
                process.terminate();process.wait(timeout=10)
        code=process.returncode
    record.update(exit_code=code,elapsed_seconds=time.monotonic()-started,ended_utc=time.time(),reason=reason)
    save(attempt/"process.json",record);(attempt/"exit_code.txt").write_text(str(code)+"\n")
    if code or reason: raise RuntimeError(f"Stage failed: {attempt}; code={code}; reason={reason}")
    progress(root,cfg,args.arch)


def orchestrate(args):
    from filelock import FileLock
    root=Path(args.output);root.mkdir(parents=True,exist_ok=True)
    cfg=read(args.config);validate_config(cfg)
    frozen=root/"config.json"
    if frozen.exists():
        assert read(frozen)==cfg,"Immutable experiment config changed; use a new output/cache identity"
    else: save(frozen,cfg)
    source=snapshot(root,Path(args.config));frozen=frozen.resolve()
    save(root/"environment.json",dependency_identity())
    data_root=Path(cfg["cache_root"])/"data"
    with FileLock(str(root/"pipeline.lock"),timeout=0):
        if args.command=="prepare":
            # A/B share one data cache. Prevent concurrent creation of its manifest/shards.
            Path(cfg["cache_root"]).mkdir(parents=True,exist_ok=True)
            with FileLock(str(Path(cfg["cache_root"])/"data.lock"),timeout=0):
                launch_stage(root,source,frozen,args,"prepare")
            return
        if args.command=="smoke":
            smoke_root=root/"smoke"/source.name;smoke_root.mkdir(parents=True,exist_ok=True)
            launch_stage(smoke_root,source,frozen,args,"prepare",smoke=True)
            launch_stage(smoke_root,source,frozen,args,"extract",smoke=True)
            for mode in ("Identity","GI"):
                launch_stage(smoke_root,source,frozen,args,"case",mode=mode,smoke=True)
            save(root/"smoke.json",dict(exit_code=0,arch=args.arch,device=args.device,source=str(source),config_sha256=sha(frozen),
                                       core_sources={n:sha(n) for n in ("r24_refine.py","r24_data.py","r24_model.py")},
                                       features=read(smoke_root/"smoke-features.json"),case=str(smoke_root/"cases"/f"{args.arch}-GI-s{cfg['seed']}")))
            return
        if args.command=="finalize":
            launch_stage(root,source,frozen,args,"finalize");return
        if not (data_root/"manifest.json").exists(): raise RuntimeError("Run prepare first")
        smoke=read(root/"smoke.json")
        assert smoke["exit_code"]==0 and smoke["arch"]==args.arch and smoke["device"]==args.device
        assert smoke["config_sha256"]==sha(frozen),"Repeat Smoke after runtime config changes"
        assert smoke["core_sources"]=={n:sha(n) for n in ("r24_refine.py","r24_data.py","r24_model.py")},"Repeat Smoke after R24 code repair"
        if args.arch=="B":
            if not args.allow_b: raise RuntimeError("B requires --allow-b after A decision")
            evidence=read(Path(args.a_output)/"statistics.json")
            if not evidence["eligible_B"]: raise RuntimeError("A fixed decision does not qualify B; stop rather than infer authorization")
            save(root/"conditional_B.json",dict(a_output=args.a_output,a_statistics_sha256=sha(Path(args.a_output)/"statistics.json")))
        launch_stage(root,source,frozen,args,"case",mode="Identity")
        launch_stage(root,source,frozen,args,"extract")
        for mode in MODES:
            # result.json alone marks a completed model; successful training alone never unlocks the next.
            case=root/"cases"/f"{args.arch}-{mode}-s{cfg['seed']}"
            if not (case/"result.json").exists(): launch_stage(root,source,frozen,args,"case",mode=mode)
            else: progress(root,cfg,args.arch)
        launch_stage(root,source,frozen,args,"finalize")
        stats=read(root/"statistics.json")
        if args.allow_confirm and stats["eligible_confirm"]:
            case=root/"cases"/f"{args.arch}-GI-s{cfg['confirm_seed']}"
            if not (case/"result.json").exists():
                launch_stage(root,source,frozen,args,"case",mode="GI",seed=cfg["confirm_seed"],bucket="confirm")
            save(root/"confirmation.json",dict(primary=stats,replication=read(case/"result.json"),
                                                statistics=confirmation_statistics(cfg,data_root,case),note="One fixed seed; no production admission"))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command",choices=("prepare","smoke","run","finalize","status","worker","delivery"))
    ap.add_argument("--config",default="mmd_r24.json");ap.add_argument("--output",default="runs/val/mmd-r24-a")
    ap.add_argument("--arch",choices=("A","B"),default="A");ap.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    ap.add_argument("--allow-b",action="store_true");ap.add_argument("--allow-confirm",action="store_true")
    ap.add_argument("--a-output",default="runs/val/mmd-r24-a")
    ap.add_argument("--stage",choices=("prepare","extract","case","finalize"));ap.add_argument("--mode",choices=("Identity",*MODES))
    ap.add_argument("--seed",type=int,default=23);ap.add_argument("--source",default=".");ap.add_argument("--smoke-data",action="store_true")
    args=ap.parse_args()
    if args.command=="delivery":
        root=Path(args.output);root.mkdir(parents=True,exist_ok=True)
        source=snapshot(root,Path(args.config));cfg=read(args.config)
        files=set(read(source/"source_manifest.json")["files"])
        files.update((args.config,cfg["reference"],"tests/test_r24_refine.py","tests/r24_cpu_smoke.py","docs/MMD_R24_execution_handoff.md"))
        missing=[p for p in files if not Path(p).is_file()]
        if missing: raise FileNotFoundError(missing)
        idx=read(cfg["asset_index"])
        required={v["path"]:v["sha256"] for v in idx["h600"].values() if isinstance(v,dict) and "path" in v and "sha256" in v}
        required.update({a["candidate"]["path"]:a["candidate"]["sha256"] for a in idx["train1400_assets"] if a["id"].startswith("F1/") or a["id"] in ("RF-native-Best","RF-native-Final","DEIM-Native-Final","RT1400-1024")})
        save(root/"push.json",dict(files={p:sha(p) for p in sorted(files)},required_existing_assets=required,
                                  pretrained_url=cfg["weight_url"],pretrained_path=cfg["weight_path"],source_manifest=str(source/"source_manifest.json")))
        print(root/"push.json");return
    if args.command=="status":
        root=Path(args.output)
        print(json.dumps(dict(progress=read(root/"progress.json") if (root/"progress.json").exists() else None,
                              statistics=read(root/"statistics.json") if (root/"statistics.json").exists() else None),ensure_ascii=False));return
    if args.command=="worker":
        child_stage(args,read(args.config));return
    orchestrate(args)


if __name__=="__main__":
    main()
