"""Per-class AP of the single models and the D-FINE increment on the strong baseline (Historical600, CPU, descriptive)."""

import argparse
from pathlib import Path

import numpy as np

import dfine_localization as loc
from e05_competition_eval import CLASSES, read_labels, validation_images


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=Path("D:/mmd-data"))
    p.add_argument("--val-list", type=Path, default=Path(".e02-split/multimodal_val_30.txt"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    D = a.dataset
    stems = [s.stem for s in validation_images(a.val_list, D)]
    truth = {s: read_labels(D / "labels" / f"{s}.txt")[0] for s in stems}
    n = np.zeros(12, int)
    for s in stems:
        for b in truth[s]:
            n[b.category] += 1
    M = D / "route2_f1_server2/route2_f1/candidates"
    clean = lambda p: {s: loc.clean(r) for s, r in loc.read_cache(p).items()}
    sets = {"rt": clean(D / "rtcache/runs/val/mmd-r7-rtdetr-jobs/job-20261126-101940/candidate-export/candidates.json.gz"),
            "yolo_e1": clean(M / "route2-e1-rgb-b8-w4.json.gz"), "yolo_e4": clean(M / "route2-e4-bal-rgb-b8-w4.json.gz"),
            "dfine_s0_last": clean(D / "dfine_records/route2_f1/candidates/route2-dfine-s0-last.json.gz"),
            "base": loc.read_zip(D / "loc/zips/base.zip"), "base+dfine_s0": loc.read_zip(D / "loc/zips/s0_last_nms.zip"),
            "base+dfine_s1": loc.read_zip(D / "loc/s1/s1_last_nms.zip")}
    pc = {k: loc.score(v, truth)["per_class"] for k, v in sets.items()}
    cols = ["rt", "yolo_e1", "yolo_e4", "dfine_s0_last", "base"]
    lines = ["# 逐类 AP50-95（%，Historical600）与 D-FINE 在强基线 F1+RT4 上的逐类增量（pp）", "",
             "| 类别 | GT 数 | " + " | ".join(cols) + " | +D-FINE s0 | +D-FINE s1 |", "|---|---:|" + "---:|" * (len(cols) + 2)]
    for i, c in enumerate(CLASSES):
        g = lambda t: 100 * pc[t][c if c in pc["base"] else str(i)]
        lines.append(f"| {c} | {n[i]} | " + " | ".join(f"{g(t):.2f}" for t in cols) +
                     f" | {g('base+dfine_s0') - g('base'):+.2f} | {g('base+dfine_s1') - g('base'):+.2f} |")
    a.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
