"""R26 CPU preparation and label-free candidate identity; no legacy CUDA imports at module scope."""
from collections import defaultdict, deque
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
from e05_competition_eval import read_labels
from r24_data import read, save, sha, unpack, write_predictions, image_path


def prepare(cfg, root):
    """Reuse the frozen scene split, never R24's synthetic anchors or oracle construction."""
    root = Path(root)
    dst = root / "data"
    if (dst / "manifest.json").exists():
        return read(dst / "manifest.json")
    old = read(cfg["r24_manifest"])
    assert len(old["train"]) == 1400 and len(old["holdout"]) == 600
    assert not set(old["train"]) & set(old["holdout"])
    scenes = old["scenes"]
    assert {scenes[s] for s in old["train"] if old["partition"][s] == "train"}.isdisjoint(
        {scenes[s] for s in old["train"] if old["partition"][s] == "val"})
    assert sha(cfg["reference"]) == cfg["reference_sha256"]
    records, dims, images = [], {}, {}
    # Only Train1400 labels construct training/validation supervision.
    for s in old["train"] + old["holdout"]:
        p = image_path(cfg["data_root"], s)
        with Image.open(p) as im:
            dims[s] = list(im.size)
        images[s] = str(p)
        if s in old["partition"]:
            gt, _ = read_labels(Path(cfg["data_root"]) / "labels" / (s + ".txt"))
            for j, b in enumerate(gt):
                xy = np.clip(b.xyxy, 0, 1)
                if np.all(xy[2:] > xy[:2]):
                    records.append(dict(stem=s, scene=scenes[s], category=b.category, target=xy.tolist(),
                                        gt_id=j, partition=old["partition"][s]))
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(cfg["reference"], dst / "baseline.json.gz")
    idx = read(cfg["asset_index"])
    truth = read(idx["h600"]["truth"]["path"])["truth"]
    save(dst / "truth.json.gz", {s: truth[s] for s in old["holdout"]})
    save(dst / "train_objects.json", records)
    manifest = dict(train=old["train"], holdout=old["holdout"], partition=old["partition"], scenes=scenes,
                    dims=dims, images=images, split_source_sha256=sha(cfg["r24_manifest"]),
                    cross_historical_scenes=old["cross_historical_scenes"],
                    train_objects_sha256=sha(dst / "train_objects.json"), baseline_sha256=cfg["reference_sha256"],
                    supervision="Train1400 GT online synthetic anchors; no parent OOF, no H600 fitting")
    save(dst / "manifest.json", manifest)
    return manifest


def member_key(category, score, coords):
    return (int(category), float(score), *map(float, coords))


def prepare_associations(cfg, root):
    """One necessary V10 Identity replay, retaining FULL members rather than the R24 shortlist."""
    from r23_claude_oracle import fuse_track, emit
    import r14_astra_research as R
    import r15_score as P
    from postproc_eval import submit
    root = Path(root)
    dst = root / "A" / "associations"
    if (dst / "index.json").exists():
        return read(dst / "index.json")
    recipe = read(cfg["recipe"])
    rep_path = Path(recipe["reference_report"])
    cand = rep_path.parent / "candidates.json.gz"
    assert sha(cand) == recipe["deimv2"]["candidate_sha256"]
    d = R.load()
    raw = P.read_candidate_rows(cand, d["stems"])
    d["banks"]["W"] = raw
    names, weights = R.components(d, dict(Y=3.5, R=2, D=2, F=4))
    names += ["W"]; weights += [4]
    wi = names.index("W")
    base = unpack(read(cfg["reference"]))
    replay, shards = {}, {}
    for s in d["stems"]:
        per = [R.nms(d["banks"][n][s], .7) if n in ("F", "W") else d["banks"][n][s] for n in names]
        # nms returns original Box objects, preserving exact native row identity even for equal values.
        raw_id = {id(b): j for j, b in enumerate(raw[s])}
        surviving = [raw_id[id(b)] for b in per[wi]]
        lookup = defaultdict(deque)
        for b, rid in zip(per[wi], surviving):
            lookup[member_key(b.category, b.confidence * weights[wi], np.clip(b.xyxy, 0, 1))].append(rid)
        trace = fuse_track(per, .75, weights, .001)
        full = emit(trace["xyxy"], trace["score"], trace["label"])
        replay[s] = submit(full, 0)
        assert replay[s] == base[s], s
        # Consume identities across every cluster before taking top100.
        all_ids = []
        for members in trace["members"]:
            ids = []
            for m in members:
                ids.append(lookup[member_key(m[0], m[1], m[4:8])].popleft() if int(m[3]) == wi else -1)
            all_ids.append(ids)
        ids = [i for i, b in enumerate(full) if b in base[s]]
        assert [full[i] for i in ids] == base[s]
        rows = [dict(candidate_id=j, cluster_id=i, category=int(trace["label"][i]),
                     anchor=trace["xyxy"][i].tolist(), members=trace["members"][i].tolist(),
                     raw_ids=all_ids[i]) for j, i in enumerate(ids)]
        path = dst / (s + ".json.gz")
        save(path, dict(rows=rows, post_nms_raw_ids=surviving))
        shards[s] = sha(path)
    write_predictions(root / "A" / "identity_replay.json.gz", replay)
    assert sha(root / "A" / "identity_replay.json.gz") == cfg["reference_sha256"]
    result = dict(names=names, weights=weights, W_index=wi, shards=shards,
                  identity_sha256=cfg["reference_sha256"], native_candidate_sha256=sha(cand))
    save(dst / "index.json", result)
    return result


def band(xy, dims):
    side = np.sqrt(np.prod((np.asarray(xy)[2:] - np.asarray(xy)[:2]) * dims))
    return 0 if side < 32 else 1 if side < 96 else 2


def visual_donors(records, dims, seed):
    """Partition-local same-class cross-scene donors. Sparse bands use nearest log-size.

    Donor RGB is canonicalized to the recipient's native crop dimensions by OnlineRows;
    category/recipient geometry and target-relative crop scale remain fixed. No same-scene fallback.
    """
    rng = np.random.default_rng(seed)
    buckets = defaultdict(list)
    keys = [(r["category"], band(r.get("anchor", r.get("target")), dims[r["stem"]])) for r in records]
    for i, key in enumerate(keys):
        buckets[key].append(i)
    donors = []
    for i, r in enumerate(records):
        pool = [j for j in buckets[keys[i]] if records[j]["scene"] != r["scene"]]
        if not pool:
            pool = [j for j,q in enumerate(records) if q["category"] == r["category"] and q["scene"] != r["scene"]]
            if not pool:
                raise ValueError(f"No same-class cross-scene donor: {keys[i]}, {r['scene']}")
            def size(j):
                q=records[j]; xy=np.asarray(q.get("anchor",q.get("target")))
                return np.log(np.maximum((xy[2:]-xy[:2])*dims[q["stem"]],1e-6))
            own=size(i)
            pool=[min(pool,key=lambda j:(float(np.square(size(j)-own).sum()),j))]
        donors.append(int(rng.choice(pool)))
    return donors
