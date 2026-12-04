"""Fit the approved R44 ExpandedContext heads for frozen production contexts.

V28 reuses its already saved R44 training population and OOF metrics. V30 and
V32 get context-matched scene-fold diagnostics from their no-Full proxies.
This script does not read Test candidates, labels, images, or Full candidates.
"""
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
if os.name != "nt":
    raise RuntimeError("R44 adaptation runs on Windows CPU only")
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import time

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

import r15_score as P
import r38_r39_evaluate as E
from e05_competition_eval import Box
from postproc_eval import fuse, submit
from r38_r39_credit import credited
from r9_cpu.d2_rt_duplicates_lib import nms
from research.r38_round8.increment import assets, resource
from research.r43.analyze import load
from research.r44.run import targets
from research.r44_production.common import ROOT, OPS, read, sha
from research.r44_production.fusion import make_pool, pool_features, rerank_pool

RECIPE = ROOT / "research/r44_production/recipes.json"
PROTOCOL = ROOT / "research/r44/protocol.json"
R44 = ROOT / "runs/research/mmd-r44"
ORIGINAL = R44 / "architecture-01/evidence"
OUT = OPS / "adaptation"
CONTEXTS = ("V28", "V30", "V32")


def params(protocol):
    return dict(protocol["head"])


def freeze_gate():
    """Require the exact production recipe that the fitted heads will serve."""
    seal_path = OPS / "freeze.json"
    if not seal_path.is_file():
        raise FileNotFoundError("Production freeze.json must exist before fitting")
    seal = read(seal_path)
    recipe_sha = sha(RECIPE)
    if seal.get("recipe_sha256") != recipe_sha:
        raise ValueError("Adaptation recipe differs from the frozen production recipe")
    if seal.get("exit_code") != 0:
        raise ValueError("Production source freeze did not complete successfully")
    return seal


def source_records(context, spec, recipe, desc):
    """Resolve the frozen H600 parents for one no-Full proxy composition."""
    base = E.baseline_streams(spec)
    extra_by_name = {r["name"]: r for r in desc["banks"]}
    additions = recipe["contexts"][context]["additions"]
    extras = {}
    for name in additions:
        if name == "C4":
            extras[name] = dict(name=name,
                path="runs/incoming/r43-c4/endpoint/candidates.json.gz",
                sha256="875e5e7a9f569e150c9606fedb6a87e922781157d28b7b8150b2d7eb4d183e08")
        elif name == "C3":
            extras[name] = dict(name=name,
                path="runs/ops/r38-c3/endpoint/candidates.json.gz",
                sha256="168e1c920eed4ef801ebb4ce8435debaf43f839ab4abf1fce173bd291466d9cc")
        elif name in extra_by_name:
            extras[name] = {**extra_by_name[name], "name": name}
        else:
            raise ValueError(f"No frozen H600 candidate for {context}/{name}")
    for rec in [*base, *extras.values()]:
        E.checked(ROOT, rec)
    return base, extras


def build_context_shard(task):
    context, shard, stems, truth, base_records, extras, recipe, fold_by_stem, out = task
    started = time.monotonic()
    dest = Path(out) / "proxies" / context / f"shard-{shard}"
    if dest.exists():
        prior=P.read(dest/'build.json')
        assert prior['exit_code']==0 and prior['context']==context and prior['stems']==stems
        return str(dest)
    dest.mkdir(parents=True, exist_ok=False)

    base_banks = [load(r, stems) for r in base_records]
    extra_banks = {name: load(rec, stems) for name, rec in extras.items()}
    weights = [float(r["weight"]) for r in base_records]
    additions = recipe["contexts"][context]["additions"]
    ordered_names = list(additions)
    all_banks = list(base_banks)
    all_weights = list(weights)
    for name in ordered_names:
        nms_thr = recipe["contexts"][context]["c4_nms"] if name == "C4" else .7
        all_banks.append({s: nms(extra_banks[name][s], nms_thr) for s in stems})
        all_weights.append(float(additions[name]))
    total = float(recipe["contexts"][context]["proxy_total_weight"])
    best_weight = float(recipe["contexts"][context]["best_weight"])
    assert abs(sum(all_weights) - total) < 1e-9, (context, sum(all_weights), total)
    names = [r["name"] for r in base_records] + ordered_names
    assert len(names) == recipe["contexts"][context]["streams"] - 1, (context, names)
    r6_index, r7_index = names.index("R6"), names.index("R7")
    spec = P.read("mmd_r38_r39_v16.json")
    credit_heads = [joblib.load(r["path"]) for r in spec["heads"]]

    pools = {}
    wbf_predictions = {}
    transfer_predictions = {}
    witnesses_r6, witnesses_r7 = {}, {}
    features, labels, folds = [], [], []
    offsets = [0]
    counts = Counter()
    for stem in stems:
        per = [bank[stem] for bank in all_banks]
        fused = fuse(per, .75, all_weights)
        pool, kinds = make_pool(
            fused,
            nms(extra_banks["C4"][stem], .9),
            nms(extra_banks["Best"][stem], .7),
            total,
            best_weight,
        )
        x = pool_features(pool, per[r6_index], per[r7_index], kinds, "ExpandedContext")
        marginal, _absolute = targets(pool, truth[stem])
        assert x.shape == (len(pool), 35) and len(marginal) == len(pool)
        x32 = pool_features(pool, per[r6_index], per[r7_index], kinds, "TransferExpanded")
        assert x32.shape == (len(pool), 32)
        old_head = credit_heads[fold_by_stem[stem]]
        wbf_predictions[stem] = credited(fused, per[r6_index], per[r7_index], old_head)
        transfer_predictions[stem] = rerank_pool(
            pool, per[r6_index], per[r7_index], kinds, old_head, "TransferExpanded")
        witnesses_r6[stem], witnesses_r7[stem] = per[r6_index], per[r7_index]
        pools[stem] = (pool, kinds.tolist(), per[r6_index], per[r7_index])
        features.append(x)
        labels.append(marginal)
        folds.append(np.full(len(pool), fold_by_stem[stem], dtype=np.int8))
        offsets.append(offsets[-1] + len(pool))
        counts["pool_rows"] += len(pool)
        counts["wbf_rows"] += int((kinds == 0).sum())
        counts["c4_rows"] += int((kinds == 1).sum())
        counts["best_rows"] += int((kinds == 2).sum())

    x = np.concatenate(features) if features else np.empty((0, 35), dtype=np.float32)
    y = np.concatenate(labels) if labels else np.empty(0, dtype=np.float32)
    fold_rows = np.concatenate(folds) if folds else np.empty(0, dtype=np.int8)
    assert x.shape == (len(y), 35) and np.isfinite(x).all() and np.isfinite(y).all()
    np.savez_compressed(dest / "training.npz", x=x, y=y, fold=fold_rows,
                        offsets=np.asarray(offsets, dtype=np.int64),
                        stems=np.asarray(stems, dtype="U"))

    # Retain pools, controls and the R6/R7 witnesses required by the 35D head.
    P.write(dest / "build.json", dict(
        context=context, shard=shard, stems=stems, counts=dict(counts),
        training_rows=len(y), feature_columns=35,
        seconds=time.monotonic()-started, resource=resource(), exit_code=0))
    # Pools are compact and also provide the coordinate-source contract used
    # by the later OOF ranker without rebuilding these WBF associations.
    from r38_r39_evaluate import save_bank
    save_bank(dest / "pool.json.gz", {s: rows for s, (rows, _k, _r6, _r7) in pools.items()})
    save_bank(dest / "baseline.json.gz", wbf_predictions)
    save_bank(dest / "transfer.json.gz", transfer_predictions)
    save_bank(dest / "r6.json.gz", witnesses_r6)
    save_bank(dest / "r7.json.gz", witnesses_r7)
    np.savez_compressed(dest / "pool_meta.npz",
        kinds=np.concatenate([np.asarray(v[1], dtype=np.int64) for v in pools.values()]),
        offsets=np.asarray(offsets, dtype=np.int64), stems=np.asarray(stems, dtype="U"))
    return str(dest)


def fit_oof(task):
    context, held_fold, input_path, model_dir, hgb_params = task
    with threadpool_limits(limits=1):
        with np.load(input_path, allow_pickle=False) as z:
            x, y, fold = z["x"], z["y"], z["fold"]
        train = fold != held_fold
        test = fold == held_fold
        if not train.any() or not test.any():
            raise ValueError(f"Empty fold partition: {context}/{held_fold}")
        model = HistGradientBoostingRegressor(**hgb_params).fit(x[train], y[train])
        pred = model.predict(x[test])
        if not np.isfinite(pred).all():
            raise ValueError(f"Nonfinite OOF utility: {context}/{held_fold}")
        path = Path(model_dir) / f"{context}-fold-{held_fold}.joblib"
        joblib.dump(model, path)
        return context, held_fold, pred, dict(
            path=str(path.resolve()), sha256=P.sha(path), train_rows=int(train.sum()),
            heldout_rows=int(test.sum()), n_features=int(model.n_features_in_),
            input_sha256=P.sha(input_path))


def fit_full(context, x, y, out, recipe, input_hash, hgb_params):
    model = HistGradientBoostingRegressor(**hgb_params).fit(x, y)
    path = out / "models" / f"{context}-full.joblib"
    joblib.dump(model, path)
    record = dict(
        context=context, method="ExpandedContext", path=str(path.resolve()),
        sha256=P.sha(path), bytes=path.stat().st_size,
        n_features=int(model.n_features_in_), params=hgb_params,
        train_rows=int(len(y)), input_sha256=input_hash,
        training_overlap="no Full parent; historical H600 selection remains",
        total_weight=float(recipe["contexts"][context]["proxy_total_weight"]),
        proxy_total_weight=float(recipe["contexts"][context]["proxy_total_weight"]),
        production_total_weight=float(recipe["contexts"][context]["total_weight"]),
        best_weight=float(recipe["contexts"][context]["best_weight"]))
    P.write(out / "models" / f"{context}-full.json", record)
    return record


class SavedUtility:
    """Adapt an already generated OOF utility vector to the production API."""
    n_features_in_ = 35

    def __init__(self, values):
        self.values = np.asarray(values, dtype=np.float64)

    def predict(self, x):
        if x.shape != (len(self.values), 35):
            raise ValueError("Saved OOF utility is misaligned with 35D pool features")
        return self.values


def main(out):
    started = time.monotonic()
    seal = freeze_gate()
    recipe = read(RECIPE)
    protocol = read(PROTOCOL)
    assert tuple(recipe["contexts"]) == CONTEXTS
    assert recipe["state"] == "frozen-before-Test1000-fusion"
    resumed=False
    if out.exists():
        guard=read(OPS/'adapt-resume-01.json')
        assert guard['recipe_sha256']==sha(RECIPE) and guard['completed_shards']==8 and guard['completed_models']==0
        for name,digest in guard['files'].items():assert sha(ROOT/name)==digest,name
        resumed=True
    out.mkdir(parents=True,exist_ok=True)
    (out / "models").mkdir(exist_ok=True)
    (out / "proxies").mkdir(exist_ok=True)

    hgb_params = params(protocol)
    _, truth, _, _, pins = assets()
    stems = list(truth)
    spec = P.read("mmd_r38_r39_v16.json")
    verified = E.check_assets(ROOT, spec)
    folds = P.read(E.checked(ROOT, spec["folds"]))["folds"]
    fold_by_stem = {r["stem"]: i for i, rows in enumerate(folds) for r in rows}
    assert set(fold_by_stem) == set(stems) and len(fold_by_stem) == 600
    scene_sets = [{r["scene"] for r in rows} for rows in folds]
    assert all(not scene_sets[i] & scene_sets[j]
               for i in range(5) for j in range(i))

    description = P.read("research/round8/box_inputs.json")
    prepared = {}
    for context in CONTEXTS:
        base_records, extras = source_records(context, spec, recipe, description)
        prepared[context] = (base_records, extras)

    context_shards = {}
    contexts_to_build = ("V30", "V32")
    if contexts_to_build:
        tasks = []
        for context in contexts_to_build:
            base_records, extras = prepared[context]
            for i, chunk in enumerate(np.array_split(stems, 4)):
                chunk = list(chunk)
                tasks.append((context, i, chunk, {s: truth[s] for s in chunk},
                              base_records, extras, recipe, fold_by_stem,
                              str(out)))
        with ProcessPoolExecutor(max_workers=4) as pool:
            built = list(pool.map(build_context_shard, tasks))
        for context in contexts_to_build:
            context_shards[context] = [p for p in built
                if P.read(Path(p) / "build.json")["context"] == context]
            context_shards[context].sort(key=lambda p: P.read(Path(p) / "build.json")["shard"])

    original = P.read(ORIGINAL / "report.json")
    assert original["exit_code"] == 0
    prior_receipt = P.read(R44 / "receipt-01/evidence/receipt.json")
    training_key = "runs/research/mmd-r44/architecture-01/evidence/training.npz"
    normalized_arrays={k.replace('\\','/'):v for k,v in prior_receipt['saved_arrays'].items()}
    expected_training_sha = normalized_arrays[training_key]['sha256']
    if P.sha(ORIGINAL / "training.npz") != expected_training_sha:
        raise ValueError("V28 training population differs from the signed R44 receipt")
    with np.load(ORIGINAL / "training.npz", allow_pickle=False) as z:
        v28_x, v28_y, v28_fold = z["base"], z["y"], z["fold"]
    v28_training_sha = P.sha(ORIGINAL / "training.npz")
    assert v28_x.shape[1] == 35 and len(v28_x) == len(v28_y) == len(v28_fold)
    full_records = {}
    full_records["V28"] = fit_full("V28", v28_x, v28_y, out, recipe,
        v28_training_sha, hgb_params)

    oof_records = []
    context_results = {"V28": dict(
        reused=True,
        source_report_sha256=P.sha(ORIGINAL / "report.json"),
        source_receipt_sha256=P.sha(R44 / "receipt-01/evidence/receipt.json"),
        source_training_sha256=v28_training_sha,
        source_training_rows=int(len(v28_y)), source_features=int(v28_x.shape[1]),
        oof_metrics=original["results"]["ExpandedContext"]["metrics"],
        oof_delta_pp=original["results"]["ExpandedContext"]["delta_pp"],
        oof_prediction_sha256=original["results"]["ExpandedContext"]["prediction_sha256"],
        transfer_metrics=original["results"]["TransferExpanded"]["metrics"],
        transfer_delta_pp=original["results"]["TransferExpanded"]["delta_pp"],
        transfer_prediction_sha256=original["results"]["TransferExpanded"]["prediction_sha256"])}

    for context in ("V30", "V32"):
        x_parts, y_parts, fold_parts = [], [], []
        for folder_s in context_shards[context]:
            with np.load(Path(folder_s) / "training.npz", allow_pickle=False) as z:
                x_parts.append(z["x"]); y_parts.append(z["y"]); fold_parts.append(z["fold"])
        x = np.concatenate(x_parts); y = np.concatenate(y_parts); fold_rows = np.concatenate(fold_parts)
        assert x.shape == (len(y), 35) and np.isfinite(x).all() and np.isfinite(y).all()
        combined = out / f"{context}-training.npz"
        np.savez_compressed(combined, x=x, y=y, fold=fold_rows)
        full_records[context] = fit_full(context, x, y, out, recipe, P.sha(combined), hgb_params)

        fits = [(context, j, str(combined), str(out / "models"), hgb_params)
                for j in range(5)]
        oof = np.full(len(y), np.nan, dtype=np.float64)
        with ProcessPoolExecutor(max_workers=3) as pool:
            for ctx, j, pred, record in pool.map(fit_oof, fits):
                assert ctx == context
                mask = fold_rows == j
                assert int(mask.sum()) == len(pred)
                oof[mask] = pred
                oof_records.append(dict(context=context, **record, held_fold=j))
        assert np.isfinite(oof).all()
        np.savez_compressed(out / f"{context}-oof-utility.npz", utility=oof, fold=fold_rows)

        # Load shard controls and apply saved OOF utility without refitting.
        truth_bank = truth
        proxy_base, proxy_transfer = {}, {}
        expanded = {}
        pos = 0
        for folder_s in context_shards[context]:
            folder = Path(folder_s)
            pool_bank = E.unpack(P.read(folder / "pool.json.gz"))
            r6_bank = E.unpack(P.read(folder / "r6.json.gz"))
            r7_bank = E.unpack(P.read(folder / "r7.json.gz"))
            with np.load(folder / "pool_meta.npz", allow_pickle=False) as z:
                offsets = z["offsets"]
                kinds_all = z["kinds"]
                chunk_stems = z["stems"].tolist()
            baseline_rows = E.unpack(P.read(folder / "baseline.json.gz"))
            transfer_rows = E.unpack(P.read(folder / "transfer.json.gz"))
            for idx, stem in enumerate(chunk_stems):
                lo, hi = int(offsets[idx]), int(offsets[idx+1])
                utility = oof[pos+lo:pos+hi]
                pool_rows = pool_bank[stem]
                kinds = kinds_all[lo:hi]
                proxy_base[stem] = baseline_rows[stem]
                proxy_transfer[stem] = transfer_rows[stem]
                if len(pool_rows) != hi-lo:
                    raise ValueError(f"Pool/meta misalignment {context}/{stem}")
                expanded[stem] = rerank_pool(
                    pool_rows, r6_bank[stem], r7_bank[stem], kinds,
                    SavedUtility(utility), "ExpandedContext")
            pos += int(offsets[-1])
        assert pos == len(oof)
        from r38_r39_evaluate import save_bank
        save_bank(out / f"{context}-expanded-oof.json.gz", expanded)
        save_bank(out / f"{context}-proxy-transfer.json.gz", proxy_transfer)
        save_bank(out / f"{context}-proxy-wbf.json.gz", proxy_base)

        baseline_metrics = E.metrics(truth_bank, proxy_base)
        transfer_metrics = E.metrics(truth_bank, proxy_transfer)
        expanded_metrics = E.metrics(truth_bank, expanded)
        context_results[context] = dict(
            reused=False, proxy_total_weight=recipe["contexts"][context]["proxy_total_weight"],
            best_weight=recipe["contexts"][context]["best_weight"], rows=int(len(y)),
            feature_columns=35, training_sha256=P.sha(combined),
            oof_metrics=expanded_metrics,
            oof_delta_pp={k:100*(expanded_metrics[k]-baseline_metrics[k]) for k in P.KEYS},
            transfer_metrics=transfer_metrics,
            transfer_delta_pp={k:100*(transfer_metrics[k]-baseline_metrics[k]) for k in P.KEYS},
            expanded_vs_transfer_pp={k:100*(expanded_metrics[k]-transfer_metrics[k]) for k in P.KEYS},
            expanded_prediction_sha256=P.sha(out/f"{context}-expanded-oof.json.gz"),
            transfer_prediction_sha256=P.sha(out/f"{context}-proxy-transfer.json.gz"),
            wbf_prediction_sha256=P.sha(out/f"{context}-proxy-wbf.json.gz"))

    report = dict(recipe_sha256=sha(RECIPE), freeze_sha256=seal["recipe_sha256"],
        protocol_sha256=sha(PROTOCOL), source_sha256=sha(__file__),
        target_source_sha256=sha(ROOT/"research/r44/run.py"),
        feature_source_sha256=sha(ROOT/"research/r44_production/fusion.py"),
        context_input_identities={context:dict(
            base_streams=[dict(name=r["name"],weight=r["weight"],sha256=r["sha256"])
                          for r in prepared[context][0]],
            additions=recipe["contexts"][context]["additions"],
            addition_sources={name:dict(path=rec["path"],sha256=rec["sha256"])
                              for name,rec in prepared[context][1].items()},
            pool_contract=recipe["pool_contract"],proxy_total_weight=recipe["contexts"][context]["proxy_total_weight"],
            best_weight=recipe["contexts"][context]["best_weight"]) for context in CONTEXTS},
        fold_manifest=spec["folds"], folds=5, scene_disjoint=True,
        resumed_saved_shards=resumed, models=full_records, heads=full_records, oof_models=oof_records, results=context_results,
        verified_assets=verified, asset_pins=pins,
        detector_forwards=0,test_reads=0,full_candidate_reads=0,
        resources=resource(),seconds=time.monotonic()-started,exit_code=0)
    P.write(out/"report.json",report)
    print(out/"report.json",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        main(args.output)
