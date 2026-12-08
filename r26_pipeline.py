"""Bounded R26 execution, independent CPU recovery, append-only attempts and shared GPU budget."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from r24_data import read, save, sha, unpack

CORE = ("r26_pipeline.py", "r26_data.py", "r26_native.py", "r26_a.py", "r26_boundary.py")
A_MODES = ("Geometry", "Distribution", "Distribution-shuffle")
B_MODES = ("Geometry", "Image-aware", "Image-shuffle")


def source_files():
    """Local Python dependency closure; no framework trees, datasets or binary artifacts."""
    pending = [Path(n) for n in CORE]
    files = set()
    while pending:
        p = pending.pop()
        if p in files or not p.is_file():
            continue
        files.add(p)
        for node in ast.walk(ast.parse(p.read_text(encoding="utf-8-sig"))):
            modules = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module] if isinstance(node, ast.ImportFrom) and node.module else []
            for module in modules:
                # Existing third-party/local framework code remains installed on Windows.
                if module.split('.')[0] in ("ultralytics", "engine"):
                    continue
                q = Path(*module.split('.'))
                for f in (q.with_suffix('.py'), q / '__init__.py'):
                    if f.is_file():
                        pending.append(f)
    return sorted(files)


def snapshot(root, cfg_path):
    files = {str(p): sha(p) for p in source_files()}
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    target = Path(root) / "source" / digest[:16]
    target.mkdir(parents=True, exist_ok=True)
    # R15 ROOT must remain the project root; core imports resolve here, legacy dependencies via PYTHONPATH.
    for p in CORE:
        shutil.copy2(p, target / p)
    shutil.copy2(cfg_path, target / "config.json")
    save(target / "source_manifest.json", dict(revision=digest, files=files, snapshot_scope="R26 core; dependency hashes recorded"))
    return target.resolve()


def publish(root):
    root = Path(root)
    results = []
    for p in sorted(root.glob("*/cases/*/result.json")):
        r = read(p); results.append(dict(path=str(p).replace('\\','/'), arch=r["arch"], mode=r["mode"], delta_pp=r["delta_pp"]))
    internal = [dict(mode=p.parent.name, result=read(p)) for p in sorted(root.glob("B/cases/*/internal.json"))]
    exports = []
    # Explicitly exclude source snapshots, native distributions, data copies and last optimizer checkpoints.
    for pattern in ("*/cases/*/result.json", "*/cases/*/score.json", "*/cases/*/internal.json",
                    "*/cases/*/train.json", "*/cases/*/inference.json", "*/cases/*/predictions.json.gz",
                    "*/cases/*/model.pt", "*/cases/*/internal_predictions.pt", "*/statistics.json",
                    "A/diagnostic.json", "B/internal_gate.json", "A/decision.json", "B/decision.json",
                    "A/native/index.json", "A/native-smoke/index.json", "smoke.json", "B/cuda_smoke.json",
                    "config.json", "complete.json", "attempts/*/process.json", "attempts/*/exit_code.txt",
                    "source/*/source_manifest.json",
                    "attempts/*/stdout.log", "attempts/*/stderr.log", "logs/*/*/exit_code.txt",
                    "logs/*/*/stdout.log", "logs/*/*/stderr.log", "logs/*/*/launcher_failure.txt", "logs/*/*/power.json", "logs/*/*/gpu_diagnostic.txt"):
        exports += [str(p).replace('\\','/') for p in root.glob(pattern) if p.is_file()]
    save(root / "progress.json", dict(completed=results, internal=internal, exports=sorted(set(exports)), updated_utc=time.time()))


def score_case(root, arch, mode):
    from r24_refine import metric_record
    root = Path(root); case = root / arch / "cases" / mode
    if (case / "result.json").exists():
        return read(case / "result.json")
    truth = unpack(read(root / "data/truth.json.gz"))
    base = unpack(read(root / "data/baseline.json.gz")); pred = unpack(read(case / "predictions.json.gz"))
    assert list(pred) == list(base)
    for s in base:
        assert [(b.category,b.confidence) for b in pred[s]] == [(b.category,b.confidence) for b in base[s]]
    sc, baseline = metric_record(truth, pred), metric_record(truth, base)
    assert abs(baseline["mAP50-95"] - .5846211900083598) < 1e-12
    result = dict(arch=arch, mode=mode, metrics=sc, baseline=baseline,
                  delta_pp={k: 100*(sc[k]-baseline[k]) for k in ("mAP50-95","AP50","AP75","AP90","AP95")},
                  class_delta_pp={k: 100*(v["AP50-95"]-baseline["per_class"][k]["AP50-95"]) for k,v in sc["per_class"].items()},
                  prediction_sha256=sha(case / "predictions.json.gz"), exit_code=0)
    save(case / "score.json", sc); save(case / "result.json", result)
    publish(root)
    return result


def statistics(root, cfg, arch):
    import numpy as np
    from r4b_evaluate import rank_diagnostics, scene_resamples
    from r9_validate_cpu import weighted_metrics
    root = Path(root); man = read(root / "data/manifest.json")
    modes = ("Identity", *(A_MODES if arch == "A" else B_MODES))
    main = "Distribution" if arch == "A" else "Image-aware"
    shuffle = "Distribution-shuffle" if arch == "A" else "Image-shuffle"
    truth = unpack(read(root / "data/truth.json.gz")); stems = man["holdout"]
    groups = {}
    for i,s in enumerate(stems):
        groups.setdefault(man["scenes"][s], []).append(i)
    nboot = cfg["bootstrap_repetitions"]
    keys = sorted(groups); largest = sorted(keys, key=lambda s:(-len(groups[s]),s))[:cfg["admission"]["largest_scene_omissions"]]
    omissions = []
    for s in largest:
        w = np.ones(len(stems), int); w[groups[s]] = 0; omissions.append(w)
    folds = [[] for _ in range(cfg["admission"]["scene_folds"])]
    for s in sorted(keys, key=lambda s:(-len(groups[s]),s)):
        folds[min(range(len(folds)), key=lambda f: len(folds[f]))].extend(groups[s])
    fw = []
    for ids in folds:
        w = np.zeros(len(stems), int); w[ids] = 1; fw.append(w)
    draws = [np.ones(len(stems),int), *scene_resamples([groups[s] for s in keys], len(stems), nboot), *omissions, *fw]
    table, scores, sizes = {}, {}, {}
    for mode in modes:
        case = root / arch / "cases" / mode
        scores[mode] = read(case / "result.json")
        pred = unpack(read(case / "predictions.json.gz"))
        rank, counts, sizes[mode] = rank_diagnostics(truth, pred, man["dims"])
        table[mode] = weighted_metrics(rank, counts, draws)
        assert abs(table[mode][0,0] - scores[mode]["metrics"]["mAP50-95"]) < 1e-12
    comparisons = {}
    for control in ("Identity", "Geometry", shuffle):
        d = 100*(table[main]-table[control])
        comparisons[control] = dict(point_pp=d[0].tolist(), ci95_pp=np.quantile(d[1:1+nboot], [.025,.975], axis=0).T.tolist(),
                                   omit_largest_scenes_pp=dict(zip(largest, d[1+nboot:1+nboot+len(largest),0].tolist())),
                                   scene_fold_pp=d[-len(folds):,0].tolist())
    v = comparisons["Identity"]
    high_bad = (any(v["ci95_pp"][j][1] < 0 for j in (3,4)) or all(v["point_pp"][j] < 0 for j in (3,4)))
    checks = dict(map_gain=v["point_pp"][0] >= cfg["admission"]["map_delta_pp"], scene_ci=v["ci95_pp"][0][0] > 0,
                  geometry=comparisons["Geometry"]["point_pp"][0] > 0,
                  shuffle=comparisons[shuffle]["point_pp"][0] > 0,
                  high_iou=not high_bad,
                  classes=sum(x>0 for x in scores[main]["class_delta_pp"].values()) >= cfg["admission"]["min_positive_classes"],
                  scenes=sum(x>0 for x in v["scene_fold_pp"]) >= cfg["admission"]["min_positive_scene_folds"],
                  omissions=min(v["omit_largest_scenes_pp"].values()) > 0)
    passed = all(checks.values())
    result = dict(arch=arch, main=main, comparisons=comparisons, checks=checks, passed=passed,
                  class_delta_pp=scores[main]["class_delta_pp"], size_diagnostics=sizes,
                  decision="independent validation required; not production" if passed else "archive this implementation; no search",
                  note="Fixed predictions, 300 scene paired draws seed20261124. No training/selection variance. H600 historical/Best87/232-shared-scene bias remains; A mapping uses no GT fit.")
    save(root / arch / "statistics.json", result); publish(root)
    return result


def cuda_smoke(cfg, root):
    """Small true-weight optimizer/restore contract, not a performance or learnability experiment."""
    import torch
    from r26_boundary import BoundaryHead, OnlineRows, boundary_loss, refine, move, optimizer_step
    from r24_model import atomic_torch, load_torch
    from torch.utils.data import DataLoader
    torch.manual_seed(cfg["seed"])
    result = {}
    for mode in B_MODES:
        torch.cuda.reset_peak_memory_stats()
        model = BoundaryHead(cfg, mode).cuda().train()
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["B"]["lr"])
        scaler = torch.cuda.amp.GradScaler()
        rows = OnlineRows(cfg, root, "train", mode)
        begin = time.monotonic(); count = 0; batch_seconds = []; previous = begin
        for batch in DataLoader(rows, batch_size=cfg["B"]["batch_size"], num_workers=cfg["B"]["workers"]):
            batch = move(batch, "cuda"); opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.float16):
                value = boundary_loss(model, batch)
            assert torch.isfinite(value)
            scaler.scale(value).backward(); optimizer_step(model,opt,scaler)
            torch.cuda.synchronize()
            now = time.monotonic(); batch_seconds.append(now-previous); previous=now
            count += len(batch["geo"])
            if count >= cfg["B"]["batch_size"]*6:
                break
        file = Path(root) / "smoke" / (mode + '.pt')
        atomic_torch(file, dict(model=model.state_dict(), optimizer=opt.state_dict(),scaler=scaler.state_dict()))
        ck = load_torch(file); model.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        model.eval(); refined, _, _ = refine(model,batch)
        assert torch.isfinite(refined).all()
        reserved = torch.cuda.max_memory_reserved()
        assert reserved <= cfg["reserved_gib_limit"] * 2**30
        steady = sum(batch_seconds[1:])/max(1,len(batch_seconds)-1)
        batches_per_epoch = (cfg["B"]["samples_per_epoch"]+cfg["B"]["batch_size"]-1)//cfg["B"]["batch_size"]
        result[mode] = dict(examples=count, seconds=time.monotonic()-begin, reserved_bytes=reserved,
                            batch_seconds=batch_seconds, steady_batch_seconds=steady,
                            steady_examples_per_second=cfg["B"]["batch_size"]/steady,
                            estimated_train_seconds=(batch_seconds[0]+(batches_per_epoch-1)*steady)*cfg["B"]["epochs"],
                            timing_note="First batch includes Windows worker startup; first-batch cost charged once per epoch, remaining five measure steady batches")
        del model, opt, ck, scaler; torch.cuda.empty_cache()
    save(Path(root) / "B/cuda_smoke.json", dict(cases=result, exit_code=0, device="cuda", config_sha256=sha(Path(root)/"config.json")))


def worker(args, cfg):
    root = Path(args.output)
    if args.stage in ("native", "native-smoke", "b-smoke", "b-train", "b-infer", "b-val") and args.mode != "Identity":
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable for the actual GPU stage")
        torch.set_num_threads(4)
    if args.stage == "prepare":
        from r26_data import prepare, prepare_associations
        prepare(cfg, root); prepare_associations(cfg, root)
        for arch in ("A","B"):
            dst = root / arch / "cases/Identity"; dst.mkdir(parents=True,exist_ok=True)
            shutil.copy2(root / "data/baseline.json.gz", dst / "predictions.json.gz")
            score_case(root, arch, "Identity")
    elif args.stage in ("native", "native-smoke"):
        from r26_native import export
        export(cfg,root,smoke=args.stage == "native-smoke")
    elif args.stage == "a-diagnostic":
        from r26_a import diagnose
        diagnose(root,cfg)
    elif args.stage == "a-fuse":
        from r26_a import fuse_case
        fuse_case(root,cfg,args.mode)
    elif args.stage == "b-smoke":
        cuda_smoke(cfg,root)
    elif args.stage == "b-train":
        from r26_boundary import train
        train(cfg,root,args.mode)
    elif args.stage in ("b-val","b-infer"):
        from r26_boundary import infer
        infer(cfg,root,args.mode,"val" if args.stage == "b-val" else "holdout",device="cpu" if args.mode == "Identity" else "cuda")
    elif args.stage == "b-gate":
        from r26_boundary import internal_gate
        internal_gate(root,cfg)
    elif args.stage == "score":
        score_case(root,args.arch,args.mode)
    elif args.stage == "finalize":
        statistics(root,cfg,args.arch)
    publish(root)


def launch(root, source, cfg, stage, arch="A", mode=None):
    """Count GPU process residency including failed attempts; CPU scoring consumes zero GPU budget."""
    root = Path(root)
    gpu = stage in ("native","native-smoke","b-smoke","b-train","b-val","b-infer") and mode != "Identity"
    used = sum(r.get("seconds", time.time()-r["start_utc"]) for r in
               (read(p) for p in root.glob("attempts/*/process.json")) if r["gpu"])
    remaining = cfg["gpu_seconds_limit"]-used
    if gpu and remaining <= 0:
        raise RuntimeError("3.5-hour cumulative GPU budget exhausted")
    attempt = root / "attempts" / (time.strftime('%Y%m%d-%H%M%S')+f'-{stage}-{mode or arch}-{time.time_ns()%1000000}')
    attempt.mkdir(parents=True)
    python = str(Path(cfg["deim_python"]).resolve()) if stage.startswith('native') else sys.executable
    command = [python,str(source / "r26_pipeline.py"),"worker","--config",str((root/"config.json").resolve()),
               "--output",str(root),"--stage",stage,"--arch",arch]
    if mode:
        command += ["--mode",mode]
    record = dict(stage=stage,arch=arch,mode=mode,gpu=gpu,start_utc=time.time(),exit_code=None,source=str(source),command=command)
    save(attempt / "process.json", record)
    env = os.environ.copy(); env.update(PYTHONUTF8="1",PYTHONPATH=os.pathsep.join([str(source),str(Path.cwd())]),OMP_NUM_THREADS="4",MKL_NUM_THREADS="4")
    if not gpu:
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    begin = time.monotonic(); reason = None
    with open(attempt / "stdout.log","wb") as out, open(attempt / "stderr.log","wb") as err:
        try:
            child = subprocess.Popen(command,stdout=out,stderr=err,env=env)
        except OSError as error:
            err.write(str(error).encode())
            record.update(exit_code=127,seconds=time.monotonic()-begin,reason="launch_failed")
            save(attempt / "process.json",record); (attempt / "exit_code.txt").write_text('127\n')
            publish(root)
            raise
        record["pid"] = child.pid; save(attempt / "process.json",record)
        try:
            code = child.wait(timeout=remaining if gpu else None)
        except subprocess.TimeoutExpired:
            reason = "gpu_budget_exceeded"
            if os.name == "nt":
                subprocess.run(["taskkill","/PID",str(child.pid),"/T","/F"],stdout=out,stderr=err)
            else:
                child.terminate()
            code = child.wait()
        finally:
            if child.poll() is None:
                child.terminate(); child.wait()
    record.update(exit_code=code,seconds=time.monotonic()-begin,reason=reason)
    save(attempt / "process.json",record); (attempt / "exit_code.txt").write_text(str(code)+'\n')
    publish(root)
    if code or reason:
        raise RuntimeError(f"{stage} failed: exit {code}, {attempt}")


def orchestrate(args, cfg):
    from filelock import FileLock
    root = Path(args.output); root.mkdir(parents=True, exist_ok=True)
    frozen = root / "config.json"
    assert cfg["schema"] == "mmd-r26-v1" and cfg["gpu_seconds_limit"] <= 12600
    if frozen.exists():
        assert read(frozen) == cfg, "Frozen config changed; preserve the original run"
    else:
        save(frozen,cfg)
    with FileLock(str(root / "pipeline.lock"),timeout=0):
        source = snapshot(root,args.config)
        def step(stage, arch="A", mode=None):
            launch(root,source,cfg,stage,arch,mode)
        if args.command == "prepare":
            step("prepare"); return
        if args.command == "smoke":
            step("native-smoke"); step("b-smoke","B")
            save(root / "smoke.json",dict(exit_code=0,core={p:sha(p) for p in CORE},config_sha256=sha(frozen)))
            publish(root); return
        if args.command == "score":
            assert args.mode
            step("score",args.arch,args.mode); return
        if args.command == "finalize":
            if args.arch == "B" and not (root / "B/internal_gate.json").exists():
                step("b-gate","B")
            if args.arch == "B" and not read(root / "B/internal_gate.json")["passed"]:
                publish(root); return
            step("finalize",args.arch); return
        smoke = read(root / "smoke.json")
        assert smoke["exit_code"] == 0 and smoke["core"] == {p:sha(p) for p in CORE}
        assert smoke["config_sha256"] == sha(frozen)
        # A and B have independent scientific gates. An A scientific stop does not prevent B.
        if not (root / "A/decision.json").exists():
            if not (root / "A/native/index.json").exists():
                step("native")
            if not (root / "A/diagnostic.json").exists():
                step("a-diagnostic")
            info = read(root / "A/diagnostic.json")
            if info["continue_minimal_fusion"]:
                for mode in A_MODES:
                    case = root / "A/cases" / mode
                    if not (case / "inference.json").exists():
                        step("a-fuse","A",mode)
                    if not (case / "result.json").exists():
                        step("score","A",mode)
                if not (root / "A/statistics.json").exists():
                    step("finalize")
                decision = read(root / "A/statistics.json")
            else:
                decision = dict(passed=False,decision="stop A: insufficient incremental localization information",diagnostic=info)
            save(root / "A/decision.json",decision); publish(root)
        if not (root / "B/internal_gate.json").exists():
            if not (root / "B/cases/Identity/internal.json").exists():
                step("b-val","B","Identity")
            for mode in B_MODES:
                case = root / "B/cases" / mode
                if not (case / "train.json").exists():
                    step("b-train","B",mode)
                if not (case / "internal.json").exists():
                    step("b-val","B",mode)
            step("b-gate","B")
        gate = read(root / "B/internal_gate.json")
        if gate["passed"]:
            for mode in B_MODES:
                case = root / "B/cases" / mode
                if not (case / "inference.json").exists():
                    step("b-infer","B",mode)
                if not (case / "result.json").exists():
                    step("score","B",mode)
            if not (root / "B/statistics.json").exists():
                step("finalize","B")
            decision = read(root / "B/statistics.json")
        else:
            decision = gate
        save(root / "B/decision.json",decision)
        save(root / "complete.json",dict(exit_code=0,A=read(root / "A/decision.json"),B=decision,production_authorized=False))
        publish(root)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command",choices=("prepare","smoke","run","score","finalize","worker","delivery","status"))
    ap.add_argument("--config",default="mmd_r26.json"); ap.add_argument("--output",default="runs/val/mmd-r26")
    ap.add_argument("--stage"); ap.add_argument("--arch",choices=("A","B"),default="A"); ap.add_argument("--mode")
    args = ap.parse_args(); cfg = read(args.config)
    if args.command == "delivery":
        files = set(map(str,source_files())) | {args.config,"run_mmd_r26_windows.ps1","r5a_windows_process.ps1",
            "tests/test_r26_contracts.py","docs/MMD_R25_cross_review.md","docs/MMD_R26_implementation_report.md",
            "docs/MMD_R26_execution_handoff.md","docs/MMD_current_status.md"}
        save(Path(args.output)/"push.json",dict(files={p:sha(p) for p in sorted(files)},
             existing_assets=[cfg["r24_manifest"],cfg["reference"],cfg["weight_path"],cfg["recipe"],cfg["asset_index"],
                              "mmd_r15_deimv2.json",".e02-split","datasets/Train2000", ".r11-envs/deim", "runs/rgbdt/"+read(cfg["recipe"])["run"]]))
    elif args.command == "status":
        publish(Path(args.output)); print(Path(args.output)/"progress.json")
    elif args.command == "worker":
        worker(args,cfg)
    else:
        orchestrate(args,cfg)


if __name__ == "__main__":
    main()
