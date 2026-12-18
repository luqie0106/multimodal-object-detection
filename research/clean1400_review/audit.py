"""Read-only descriptive counts for previously sealed S0. No new AP scoring."""
import statistics
import sys
from pathlib import Path
from clean_inputs import BASE, check, clean, iou, query, read, training, truth


def audit(root):
    pred, gt = clean(root), truth(root)
    check(gt.keys() == pred.keys() and sum(map(len, gt.values())) == 4028, "H600")
    scene = read(root / "runs/val/mmd-r4-claude-diagnostics/scene_lists.json",
                 "130c5025503c85d13d6a2634d968052f67df1267370f0b7bd4301837ec4a5964")
    scores = read(root / BASE / "base-scores.json",
                  "bb7456f8bfd32a500710731c81a16036c3386470fe87067523fc77cadf75aa27")["Clean1400-25"]
    for key in ("full", "shared", "novel"):
        subset = scores[key]
        common = statistics.mean(v["AP50-95"] for k, v in subset["per_class"].items()
                                 if k != "tricycle")
        print(key, "12-class / 11-common %", 100*subset["mAP50-95"], 100*common)
    print("class AP% GT novelGT hits50 dup bg bgTop20 bgAbsent absentImages midIoU tail50")
    for c, (label, ap) in enumerate(scores["full"]["per_class"].items()):
        objs = [(s, g) for s in gt for g in gt[s] if g[0] == c]
        ranked = sorted(((s, i, p) for s in pred for i, p in enumerate(pred[s]) if p[0] == c),
                        key=lambda row: -row[2][5])[:len(objs)]
        used, absent = set(), []
        dup = bg = early = mid = 0
        for s, pos, p in ranked:
            same = sorted(((iou(p, g), i) for i, g in enumerate(gt[s]) if g[0] == c),
                          key=lambda t: -t[0])
            win = next((i for v, i in same if v >= .5 and (s, i) not in used), None)
            if win is not None:
                used.add((s, win))
            elif same and same[0][0] >= .5:
                dup += 1
            if same and .5 <= same[0][0] < .75:
                mid += 1
            if all(iou(p, g) < .1 for g in gt[s]):
                bg += 1
                early += pos < 20
                if not same:
                    absent.append(s)
        tail = 0
        for s, g in objs:
            vals = [iou(g, p) if p[0] == c else 0 for p in pred[s]]
            tail += max(vals, default=0) >= .5 > max(vals[:90], default=0)
        print(label, round(100*ap["AP50-95"], 3), len(objs),
              sum(s in scene["novel"] for s, _ in objs), len(used), dup, bg, early,
              len(absent), len(set(absent)), mid, tail)
    print("B700 train / H600 eligible", len(training(root, pred)), len(query(pred)))


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
