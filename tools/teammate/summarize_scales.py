"""Summarize an e05_scale_sweep.sh output directory as a markdown table (scores in percent)."""

import json
import sys
from pathlib import Path


def read(path, parse):
    return parse(path.read_text(encoding="utf-8")) if path.exists() else None


def collect(sweep):
    rows = []
    for exit_file in sorted((sweep / "logs").glob("imgsz_*.exit_code"), key=lambda p: int(p.stem.split("_")[1])):
        name = exit_file.stem
        score = read(sweep / name / "score.json", json.loads)
        comparison = read(sweep / name / "comparison.json", json.loads)
        rows.append({
            "scale": int(name.split("_")[1]), "exit": int(exit_file.read_text()), "score": score,
            "seconds": comparison["inference_seconds"] if comparison else None,
            "vram": read(sweep / "logs" / f"{name}.vram_peak_mib", int),
        })
    return rows


def table(rows):
    pct = lambda v: "-" if v is None else f"{100 * v:.4f}"
    base = next((r for r in rows if r["score"]), None)
    lines = [f"| imgsz | exit | mAP50-95 | Δ vs {base['scale'] if base else '-'} (pp) | AP50 | AP75 | AP90 | AP95 | infer s | peak GPU MiB |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        s = r["score"]
        m = s["mAP50-95"] if s else None
        delta = "-" if m is None else f"{100 * (m - base['score']['mAP50-95']):+.4f}"
        cells = [pct(m), delta, pct(s and s["mAP50"]), pct(s and s["AP75"]),
                 pct(s and s["by_iou"]["0.90"]), pct(s and s["by_iou"]["0.95"]),
                 "-" if r["seconds"] is None else f"{r['seconds']:.1f}", "-" if r["vram"] is None else str(r["vram"])]
        lines.append(f"| {r['scale']} | {r['exit']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    print(table(collect(Path(sys.argv[1]))))
