#!/usr/bin/env python3
"""A0 only, frozen 7b58c09. Standard library; no images/models/forward or held-out scoring."""
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
import re
import resource
import struct
import time

ROOT = Path.cwd()
JOB = Path(__file__).resolve().parent.parent
BASE = "runs/research/c3r-20261214a/"
UP = "runs/research/ecdet_x_migration_20261209/source-guarded-04/ecdetseg/engine/"
A = BASE + "A.json"
SPLIT = BASE + "split.json"
C = "runs/research/native-g-paired-20261216a/C/train.json"
R4 = "runs/val/mmd-r4a-scene-reviewed.json"
SOURCES = {
    A: "69f8802e854f4fb58b7cc062e6b04bbb57aa93d2f27dcb5d9896e55c9f661665",
    C: "322e68dc8462f18a337952469a8bc2fa0444c18666227321995e12ad2cd01a3c",
    SPLIT: "d17a87e550f0bef689b9fba5b6e3b46882f6c820addfdc6b75f66f314036f2d3",
    R4: "2f81b0167c74afae5fb2ae193dafdd32b49ffa26d9dcd754158fdb5207e9deb2",
    BASE + "cfg/ecdet/ecdet_x_tx_1024_mmd.yml": "7ee8a1a0d69b3f6b7de9334e14a05fc7ffff344323282b001ad6225bd50db538",
    BASE + "cfg/ecdet/ecdet_x_tx_1024_mmd_formal.yml": "463f51b9594cc0219f8716073aa8e43952607d4ef0b70699556942928fd779f0",
    UP + "edgecrafter/criterion.py": "561e20b547f88937a875cd4553e517b20fbd558a826b7c0bf0edaa42af0d3e26",
    UP + "data/dataset/coco_dataset.py": "2da84de09880ccb1f83dcc7dc1c6c198fdc9aef659560de4174028a819d86a87",
    UP + "data/transforms/container.py": "9a083cf5fb54946787b4c7848dfc379e632e4c675d828a09bbc0523e83b359d9",
    "/home/luqie/miniconda3/envs/fusion/lib/python3.10/site-packages/torchvision/transforms/v2/functional/_geometry.py":
        "e502f821d415ef63e4257eb573803933858babad22853401ea0d4f13db4caa63",
    "/home/luqie/miniconda3/envs/fusion/lib/python3.10/site-packages/torchvision/transforms/v2/functional/_misc.py":
        "397bb8193085f62ff5973ed3eb680a704b3de1f6813bbc32626a543829e45046",
}
EPOCHS = (48, 49)
CLS = ("light", "car")
BINS = ("<32^2", "32^2..<96^2", ">=96^2")
F32 = struct.Struct("<f")
SEED = 20261216
APPROVAL = "Sentinel_3d26f28620d48191a6a8869d4981991d"
FROZEN = "7b58c097bf9b272c55c19e7f9dd54546113d27a5"
OFFICIAL_SUM = (700, 318, 5093)


def read(name):
    raw = Path(name).read_bytes()
    assert sha256(raw).hexdigest() == SOURCES[name], f"asset identity {name}"
    return raw


def dump(path, obj):
    tmp = path.with_suffix(".tmp")
    with tmp.open("x") as out:
        json.dump(obj, out, ensure_ascii=False, indent=2, allow_nan=False, sort_keys=True)
        out.write("\n")
    tmp.rename(path)


def f32(x):
    return F32.unpack(F32.pack(x))[0]


def valid(box, w, h):
    x1, y1, x2, y2 = box
    ww, hh = f32(x2 - x1), f32(y2 - y1)
    return ww >= 1 and hh >= 1 and f32(ww * hh) >= 1 and 0 <= x1 <= x2 <= w and 0 <= y1 <= y2 <= h


def effective(ann, w, h):
    if ann.get("iscrowd", 0) != 0:
        return "iscrowd"
    x, y, bw, bh = (f32(v) for v in ann["bbox"])
    assert all(math.isfinite(v) for v in (x,y,bw,bh))
    box = (min(w,max(0,x)), min(h,max(0,y)), min(w,max(0,f32(x+bw))), min(h,max(0,f32(y+bh))))
    if not (box[2] > box[0] and box[3] > box[1]):
        return "nonpositive_after_coco_clip"
    if not valid(box,w,h):
        return "first_sanitize"
    sx,sy = f32(1024/w),f32(1024/h)
    x1,y1,x2,y2 = box
    both = [(x1,y1,x2,y2), (f32(w-x2),y1,f32(w-x1),y2)]
    flags = [valid(tuple(f32(t * r) for t,r in zip(z,(sx,sy,sx,sy))),1024,1024) for z in both]
    if flags[0] != flags[1]:
        raise ValueError("flip-dependent target eligibility; C logs no exact flip choices; stop, no guessed denominator")
    return "effective" if flags[0] else "second_sanitize"


def extract_only_a_groups(raw, stems):
    block = re.search(rb'(?ms)^  "scene_groups": \{\n(.*?)^  \}', raw)
    assert block is not None, "R4 stable formatted group map changed"
    out = {}
    wanted = {json.dumps(stem,ensure_ascii=False).encode():stem for stem in stems}
    for line in block.group(1).splitlines():
        key,sep,val = line.strip().partition(b": ")
        if sep and key in wanted:
            name = wanted[key]
            assert name not in out
            out[name] = json.loads(val.rstrip(b","))
    # C-3R uses the R4 map values verbatim, including reviewed alias/group strings.
    assert set(out) == set(stems) and all(isinstance(v, str) and bool(v) for v in out.values())
    return out


def mass(xs):
    return sum((e[1] for e in xs), Fraction())


def classify(seed_data, effective_by_img, group_by_img, names, orders):
    strata, scene_n, scene_coeff = defaultdict(list), defaultdict(Counter), defaultdict(dict)
    scene_bins = defaultdict(lambda: defaultdict(Counter))
    gt_n = Counter()
    for iid, rows in effective_by_img.items():
        g = group_by_img[iid]
        for aid, ci, k in rows:
            scene_n[ci][g] += 1
            scene_bins[ci][g][k] += 1
            gt_n[ci] += 1
    n_all = 0
    hist = Counter()
    for ep, order in zip(EPOCHS,orders):
        for index in range(0,len(order),2):
            batch = [(iid,row) for iid in order[index:index+2] for row in effective_by_img[iid]]
            n_all += len(batch)
            hist[len(batch)] += 1
            for iid,(aid,ci,k) in batch:
                g = group_by_img[iid]
                a = Fraction(1,max(1,len(batch)))
                sm = scene_coeff[ci]
                sm[g] = sm.get(g,Fraction()) + a
                if names[ci] in CLS:
                    strata[ci,ep,k].append((aid,a,g))
    assert n_all == 2*sum(gt_n.values()) and sum(hist.values()) == 700
    assert sum(sum(m.values()) for m in scene_coeff.values()) == 700 - hist[0]
    assert set(gt_n) == set(names)
    by_class, summaries, reasons, tops = {}, {}, [], {}
    for ci, name in names.items():
        counts, m = scene_n[ci], scene_coeff[ci]
        assert set(counts) == set(m) and gt_n[ci] == sum(counts.values())
        tot = sum(m.values())
        top = min(m, key=lambda g: (-m[g],g))
        p = m[top]/tot
        by_class[name] = {
            k: dict(unique_effective_gt=counts[k], nominal_mass=float(m[k]), share=float(m[k]/tot))
            for k in sorted(m)
        }
        summaries[name] = dict(
            effective_gt=gt_n[ci], effective_groups=len(m), top_group=top,
            top_gt=counts[top], rest_gt=gt_n[ci]-counts[top], top_share=float(p),
            exact_top_share=str(p), total_nominal_coefficient=float(tot),
            top_gt_area_buckets={b:scene_bins[ci][top][i] for i,b in enumerate(BINS)},
            rest_gt_area_buckets={b:sum(x[i] for g,x in scene_bins[ci].items() if g!=top) for i,b in enumerate(BINS)},
        )
        if name in CLS:
            tops[name] = (ci,top,tot,p)
            if len(m)<30: reasons.append(name+": fewer than 30 effective scene groups")
            if counts[top]<30 or gt_n[ci]-counts[top]<30:
                reasons.append(name+": dominant or remaining support below 30 unique effective GT")
            if name=="light" and p<Fraction(35,100):
                reasons.append("light: max nominal scene share below .35")
    rng = random.Random(seed_data)
    sham, light_changes = {}, Fraction()
    if not reasons:
        for name in CLS:
            ci,top,tot,p = tops[name]
            if p < Fraction(35,100):
                sham[name] = {"status":"not_intervened_p_below_0.35"}
                continue
            d = min(p/2,1-p)
            w_top,w_other = 1-d/p,1+d/(1-p)
            assert Fraction(1,2) <= w_top <= w_other <= 2
            assert p*w_top+(1-p)*w_other == 1
            mixed, changed, details = 0, Fraction(), []
            for ep in EPOCHS:
                for k in range(3):
                    original = strata[ci,ep,k]
                    all_mass = mass(original)
                    target = mass([e for e in original if e[2]==top])
                    mixed += 0 < target < all_mass
                    order = original.copy()
                    rng.shuffle(order)
                    remaining = target
                    transfer = Fraction()
                    fractional = 0
                    for aid,a,g in order:
                        allocated = min(remaining,a)
                        remaining -= allocated
                        transfer += abs(allocated - (a if g==top else 0))
                        fractional += 0 < allocated < a
                    assert remaining == 0 and fractional <= 1
                    changed += transfer
                    details.append(dict(epoch=ep,area_bucket=BINS[k],events=len(original),
                                        mass=float(all_mass),top_mass_preserved=float(target),
                                        reassigned_mass=float(transfer),fractional_events=fractional))
            sham[name] = dict(mixed_strata=mixed, reallocated_nominal_fraction=float(changed/tot),
                              exact_fraction=str(changed/tot), top_scalar=float(w_top),
                              rest_scalar=float(w_other), strata=details)
            if name=="light":
                light_changes = changed/tot
                if mixed==0: reasons.append("light: no mixed class-size-epoch stratum")
                if light_changes<Fraction(1,10):
                    reasons.append("light: absolute reassignment mass below 10%")
    return dict(decision="STOP_A0" if reasons else "PASS_A0_ONLY_PROPOSAL_ELIGIBLE",
                stop_reasons=reasons, summary=summaries, class_scenes=by_class,
                sham_precheck=sham, denominator_histogram_across_both_epochs=hist,
                effective_gt_occurrences_two_epochs=n_all)


def main():
    started=time.monotonic()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "" and len(os.sched_getaffinity(0))==1
    assert Path("/sys/fs/cgroup").is_dir()
    cgp = Path("/sys/fs/cgroup") / next(x.split(":",2)[2].strip().lstrip("/")
                    for x in Path("/proc/self/cgroup").read_text().splitlines() if x.startswith("0::"))
    assert (cgp/"memory.swap.max").read_text().strip()=="0"
    assert (cgp/"memory.max").read_text().strip()==str(1<<30)
    assert (cgp/"pids.max").read_text().strip()=="4"
    raw = {p:read(p) for p in SOURCES}
    a, c, split = [json.loads(raw[p]) for p in (A,C,SPLIT)]
    assert split["source"] == SOURCES[R4] and split["ann_hash"]["A"] == SOURCES[A]
    assert tuple(split["summary"]["A"][k] for k in ("images","scenes","instances")) == OFFICIAL_SUM
    assert c["arm"]=="C" and c["epochs"]==2 and c["updates"]==c["ema_updates"]==700
    assert c["sample_payload_sha256"]=="a02567333392075f56344cd0817b19707242b770ea56690276b75ee72584c7a2"
    imgs = {x["id"]:x for x in a["images"]}
    names = {x["id"]:x["name"] for x in sorted(a["categories"],key=lambda x:x["id"])}
    assert len(imgs)==len(a["images"])==700 and set(names)==set(range(12))
    assert all(name in names.values() for name in CLS)
    assert len(c["order"])==2 and all(len(e)==700 and set(e)==set(imgs) for e in c["order"])
    names_by_img = {iid:Path(img["file_name"]).stem for iid,img in imgs.items()}
    assert len(set(names_by_img.values()))==700
    groups = extract_only_a_groups(raw[R4],set(names_by_img.values()))
    group_by_img = {iid:groups[stem] for iid,stem in names_by_img.items()}
    assert len(set(group_by_img.values()))==318
    remaining = {iid:[] for iid in imgs}
    raw_counts, filtered = Counter(),Counter()
    seen = set()
    for ann in a["annotations"]:
        iid,aid,ci = (ann[k] for k in ("image_id","id","category_id"))
        assert aid not in seen and iid in imgs and ci in names
        seen.add(aid)
        raw_counts[names[ci]] += 1
        im=imgs[iid]
        status=effective(ann,im["width"],im["height"])
        filtered[status]+=1
        if status=="effective":
            bw,bh=ann["bbox"][2:]
            area=bw*bh
            k=0 if area<32**2 else 1 if area<96**2 else 2
            remaining[iid].append((aid,ci,k))
    assert len(seen)==5093 and [raw_counts[names[i]] for i in range(12)]==split["summary"]["A"]["counts"]
    result=classify(SEED, remaining,group_by_img,names,c["order"])
    assert (cgp/"memory.swap.current").read_text().strip()=="0"
    r=resource.getrusage(resource.RUSAGE_SELF)
    cpu_stat={k:int(v) for k,v in (x.split() for x in (cgp/"cpu.stat").read_text().splitlines())}
    result.update(schema="mmd-landscape-a0-v1", approval=APPROVAL, preregistration=FROZEN,
                  assets_sha256=SOURCES, scope="A700 labels + original C batch order only; nominal positive coefficients; no graphics, weights or scoring",
                  areas="unclipped original xywh width*height", shuffle_seed=SEED,
                  shuffle_order="light then car, epoch 48 then 49, ascending area bin; shuffle logged batch and annotation order",
                  reschedule=False, service=dict(gpu_requested=0, cpu_user_seconds=r.ru_utime,
                  cpu_system_seconds=r.ru_stime, max_rss_kib=r.ru_maxrss,
                  cpus=sorted(os.sched_getaffinity(0)), swap_bytes=0, cgroup_cpu_usage_usec=cpu_stat["usage_usec"],
                  cgroup_memory_peak_bytes=int((cgp/"memory.peak").read_text()),
                  script_wall_seconds=time.monotonic()-started),
                  raw_gt=raw_counts, eligibility=filtered, image_sizes="A metadata only")
    dump(JOB/"a0.result.json",result)
    print(json.dumps({k:result[k] for k in ("decision","stop_reasons","eligibility","service")}),flush=True)


if __name__=="__main__":
    main()
