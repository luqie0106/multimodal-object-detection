"""Recompute from the pinned Markdown table and the four-recipe P13 CSV. No raw labels."""
import csv
import sys
from decimal import Decimal as D
from pathlib import Path


def compute(report, archive):
    rows = []
    for line in Path(report).read_text(encoding="utf8").split("### 全类别新增")[0].splitlines():
        if not line.startswith("| ") or "→" not in line or "端点" in line:
            continue
        name, total, light = [s.strip() for s in line.split("|")[1:4]]
        vals = list(map(D, (total + "/" + light).split("/")))
        p2, p13, l2, l13 = vals
        rows.append([name, *vals, p2 - l2 / 12, p13 - l13 / 12])
    assert len(rows) == len({r[0] for r in rows}) == 13
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow("endpoint total_P2 total_P13 light_P2 light_P13 other_contrib_P2 other_contrib_P13".split())
    for name, *v in rows:
        writer.writerow([name, *(format(x, ".6f") for x in v)])
    for i, title in [(1, "total"), (3, "light"), (5, "other contribution")]:
        print(title, "both positive:", [r[0] for r in rows if min(r[i:i+2]) > 0], file=sys.stderr)
    with open(archive, encoding="utf8") as f:
        g = {r["group"]: r for r in csv.DictReader(f)}
    for key in ["miss_all_50", "hit_all_50_miss_all_75", "hit_all_75_miss_all_90"]:
        print(key, "without same-class overlap:", g["other"][key], "/", g["all"][key], file=sys.stderr)


if __name__ == "__main__":
    compute(*sys.argv[1:])
