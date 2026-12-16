"""Static A700 center assignment, pinned 5561d67 / 67e6ee7 §B. No image reads."""
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
import sys
import time

INPUT = Path("runs/research/c3r-20261214a/A.json")
CANVAS = 1024
SOURCE_RECEIPT = "f6289452a72cd1396afdca45afb356f7be72dc63/docs/evidence/c3r-20261214/fa/receipt-compact.json"
A_IMAGES, A_GT = 700, 5093


def positive_range(a, b, stride):
    center = (a + b) / 2
    lo, hi = max(a, center - 1.5 * stride), min(b, center + 1.5 * stride)
    # Closed geometric boundaries; coordinates are evaluated in binary64.
    return range(max(0, math.ceil(lo / stride - .5)),
                 min(CANVAS // stride - 1, math.floor(hi / stride - .5)) + 1)


def group(longest, shortest, area, stride):
    yield "all"
    yield f"stride{stride}"
    yield ("long<16" if longest < 16 else "long16-<32" if longest < 32 else
           "long32-<64" if longest < 64 else "long64-<128" if longest < 128 else "long>=128")
    yield ("short<8" if shortest < 8 else "short8-<16" if shortest < 16 else
           "short16-<32" if shortest < 32 else "short>=32")
    yield ("area<32^2" if area < 32**2 else "area32^2-<96^2" if area < 96**2 else "area>=96^2")


def audit(obj):
    images = {im["id"]: (im["width"], im["height"]) for im in obj["images"]}
    gt = obj["annotations"]
    if len(obj["images"]) != A_IMAGES or len(images) != A_IMAGES or len(gt) != A_GT:
        raise ValueError("Frozen A700 counts mismatch")
    if not all(isinstance(w, int) and isinstance(h, int) and w > 0 and h > 0 for w, h in images.values()):
        raise ValueError("Invalid A700 image-dimension metadata")
    if {c["id"] for c in obj["categories"]} != set(range(12)):
        raise ValueError("A700 class identities differ from native training")
    if len({a["id"] for a in gt}) != len(gt):
        raise ValueError("Duplicate A700 GT identities")
    gt_by_image = defaultdict(list)
    all_groups = defaultdict(Counter)
    skipped = Counter()
    clipping = 0
    for index, ann in enumerate(gt):
        im = ann["image_id"]
        W, H = images[im]
        if ann["category_id"] not in range(12):
            raise ValueError("A700 label outside native class order")
        if ann.get("iscrowd", 0) != 0:
            skipped["crowd"] += 1
            continue
        x, y, w, h = ann["bbox"]
        if not all(math.isfinite(v) for v in (x, y, w, h)):
            raise ValueError("Nonfinite A700 annotation")
        native = (x, y, x+w, y+h)
        # Match native COCO clamp before applying static 1024-square resize.
        clipped = tuple(min(k, max(0., v)) for v, k in zip(native, (W,H,W,H)))
        clipping += clipped != native
        X0,Y0,X1,Y1 = clipped
        if X1-X0 < 1 or Y1-Y0 < 1:
            skipped["invalid_or_subpixel_source"] += 1
            continue
        x0,y0,x1,y1 = [CANVAS*v/k for v,k in zip(clipped,(W,H,W,H))]
        w,h = x1-x0,y1-y0
        if min(w,h) < 1:
            skipped["subpixel_1024"] += 1
            continue
        longest, shortest, area = max(w,h), min(w,h), w*h
        stride = 8 if longest < 64 else 16 if longest < 128 else 32
        gt_by_image[im].append((index, area, stride, longest, shortest, x0, y0, x1, y1))

    by_stride, by_img = defaultdict(Counter), Counter()
    for items in gt_by_image.values():
        contenders = defaultdict(list)
        pre, post = Counter(), Counter()
        fought = False
        for row, area, stride, longest, shortest, x0, y0, x1, y1 in items:
            for iy in positive_range(y0,y1,stride):
                for ix in positive_range(x0,x1,stride):
                    contenders[stride,iy,ix].append((area,row))
                    pre[row] += 1
        for (stride,iy,ix), claims in contenders.items():
            winner = min(claims)[1]  # area then original annotation order
            post[winner] += 1
            p = by_stride[stride]
            p["unique_won_sites"] += 1
            p["claims"] += len(claims)
            if len(claims) > 1:
                p["contested_sites"] += 1
                p["lost_claims"] += len(claims)-1
                p["max_claimants"] = max(p["max_claimants"], len(claims))
                fought = True
        by_img["images_with_gt"] += 1
        by_img["images_with_contested_sites"] += fought
        for row, area, stride, longest, shortest, *_ in items:
            p,q = pre[row], post[row]
            for key in group(longest,shortest,area,stride):
                acc = all_groups[key]
                acc["GT"] += 1
                acc["any"] += q > 0
                acc["two"] += q >= 2
                acc["zero"] += q == 0
                acc["zero_by_grid"] += p == 0
                acc["zero_after_contention"] += p > 0 and q == 0
                acc["lost_any_site"] += p > q
                acc["positive_claims_before"] += p
                acc["won_sites"] += q
                acc[f"n_won_{q}"] += 1
    for s in (8,16,32):
        _ = by_stride[s]
        _ = all_groups[f"stride{s}"]
    total = all_groups["all"]
    if total["GT"] + sum(skipped.values()) != A_GT or total["zero"] != total["zero_by_grid"] + total["zero_after_contention"]:
        raise RuntimeError("GT audit counts did not conserve")
    if total["won_sites"] != sum(a["unique_won_sites"] for a in by_stride.values()):
        raise RuntimeError("Positive-site counts did not conserve")
    checks = {"has_one_or_more_ge_90": total["any"] * 100 >= 90 * A_GT,
              "has_two_or_more_ge_70": total["two"] * 100 >= 70 * A_GT}
    return {"status": "SUPPORT_PASS" if all(checks.values()) else "SUPPORT_STOP",
            "gate_checks": checks, "whole_denominator_GT": A_GT,
            "valid_gt_groups": {k:dict(v) for k,v in sorted(all_groups.items())},
            "gt_excluded_native": dict(skipped), "bbox_clipped_count": clipping,
            "images": dict(by_img), "site_contention": {s:dict(v) for s,v in sorted(by_stride.items())},
            "gate_pct": {"one_or_more": total["any"]*100/A_GT, "two_or_more": total["two"]*100/A_GT}}


def main():
    start_cpu, start_wall = time.process_time(), time.monotonic()
    # The launcher obtains this exact value programmatically from the pinned historical receipt.
    expected = os.environ["MMD_A700_SHA256"]
    if len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
        raise ValueError("Malformed expected A700 hash")
    doc = INPUT.read_bytes()
    sha = hashlib.sha256(doc).hexdigest()
    if sha != expected:
        raise ValueError("A700 annotations differ from F_A training receipt")
    result = audit(json.loads(doc))
    result.update({"A_sha256": sha, "A_bytes": len(doc), "n_images": A_IMAGES,
                   "source_receipt": SOURCE_RECEIPT, "algo": "static 1024 center points 5561d67",
                   "python_cpu_s": time.process_time()-start_cpu,
                   "python_wall_s": time.monotonic()-start_wall})
    payload = json.dumps(result, allow_nan=False, indent=2) + "\n"
    Path(sys.argv[1]).write_text(payload)
    print(result["status"], json.dumps(result["gate_pct"], allow_nan=False))


if __name__ == "__main__":
    main()
