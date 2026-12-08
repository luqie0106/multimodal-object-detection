"""P0-B analysis of run.jsonl (run on tx; numpy only). Writes summary.json and per-item CSVs.
Reliability gates are calibrated on the NULL control (IR from a different scene of the same size): the gate is the smallest
threshold whose null false-accept rate is <= NULL_FA. No H600/Test1000 data is used.
Usage: p0b_analyze.py run.jsonl OUTDIR
"""
import json, sys, math, csv
from pathlib import Path
import numpy as np

NULL_FA = 0.02
rows = [json.loads(l) for l in open(sys.argv[1])]
out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
err = [r for r in rows if "error" in r]
rows = [r for r in rows if "error" not in r]
INV = {x["stem"]: x for x in json.load(open("/tmp/align_p0b/inventory.json"))["items"]}
S = {"n_total": len(rows) + len(err), "n_error": len(err), "errors": [e["stem"] for e in err][:10]}


def pct(a, q=(5, 25, 50, 75, 95)):
    a = np.asarray(a, float)
    return {f"p{p}": float(np.percentile(a, p)) for p in q} if a.size else {}


def ok_g(g):
    return g.get("ncc") is not None and g.get("mind") is not None and "sx_in" in (g["mind"] or {})


# ---------------------------------------------------------------- global gate calibration (NULL)
nulls = [r["null_g"] for r in rows if "null_g" in r and ok_g(r["null_g"])]
real_loc = [r for r in rows if "null_g" in r and ok_g(r["g"])]
nnp = np.array([g["ncc"]["peak"] for g in nulls])
nnr = np.array([g["ncc"]["peak"] - g["ncc"]["second"] for g in nulls])
npsr = np.array([g["ncc"]["psr"] for g in nulls])


def gate_g(g, thr_peak, thr_margin, agree_in=4.0):
    n, m = g["ncc"], g["mind"]
    if n["boundary"]:
        return False
    if n["peak"] < thr_peak or (n["peak"] - n["second"]) < thr_margin:
        return False
    d = math.hypot(n["sx_in"] - m["sx_in"], n["sy_in"] - m["sy_in"])
    return d <= agree_in


# thresholds: choose the smallest (peak, margin) on a grid s.t. null FA <= NULL_FA with the agreement test on
best = None
for tp in np.arange(0.10, 0.90, 0.01):
    for tm in (0.0, 0.01, 0.02, 0.03, 0.05, 0.08):
        fa = np.mean([gate_g(g, tp, tm) for g in nulls])
        if fa <= NULL_FA:
            if best is None or tp < best[0]:
                best = (float(tp), float(tm), float(fa))
            break
S["global_gate"] = {"null_n": len(nulls), "null_peak_pcts": pct(nnp, (50, 90, 95, 99)), "chosen_peak": best[0], "chosen_margin": best[1],
                    "null_false_accept": best[2], "agree_in_px": 4.0}
TP, TM = best[0], best[1]
S["global_gate"]["null_peak_vs_second_note"] = "gate = NCC peak>=TP & peak-second>=TM & not on search boundary & MIND agrees within 4 input px"

G = []
for r in rows:
    g = r["g"]
    if not ok_g(g):
        G.append({"stem": r["stem"], "ok": False, "r": r}); continue
    rel = gate_g(g, TP, TM)
    G.append({"stem": r["stem"], "ok": True, "rel": rel, "r": r})
nG = len(G)
nrel = sum(1 for x in G if x.get("rel"))
S["global"] = {"n": nG, "reliable": nrel, "reliable_frac": nrel / nG,
               "fail_frac": 1 - nrel / nG}

# per-family / size reliability + distributions
def grp(keyf):
    d = {}
    for x in G:
        d.setdefault(keyf(x["r"]), []).append(x)
    return d


def summarize_group(items):
    rel = [x for x in items if x.get("rel")]
    o = {"n": len(items), "reliable": len(rel), "rel_frac": len(rel) / len(items)}
    if rel:
        sx = np.array([x["r"]["g"]["ncc"]["sx_in"] for x in rel]); sy = np.array([x["r"]["g"]["ncc"]["sy_in"] for x in rel])
        mag = np.hypot(sx, sy)
        o.update({"sx_in": pct(sx), "sy_in": pct(sy), "abs_sx_med": float(np.median(np.abs(sx))), "abs_sy_med": float(np.median(np.abs(sy))),
                  "mag_in": pct(mag, (50, 90, 99)),
                  "frac_axis_gt80": float(np.mean((np.abs(sx) > 80) | (np.abs(sy) > 80))),
                  "frac_axis_gt40": float(np.mean((np.abs(sx) > 40) | (np.abs(sy) > 40))),
                  "frac_axis_gt16": float(np.mean((np.abs(sx) > 16) | (np.abs(sy) > 16))),
                  "frac_sx_gt80": float(np.mean(np.abs(sx) > 80)), "frac_sy_gt80": float(np.mean(np.abs(sy) > 80)),
                  "frac_mag_gt113": float(np.mean(mag > 113.14))})
    return o


S["global_by_size"] = {str(k): summarize_group(v) for k, v in grp(lambda r: r["W"]).items()}
S["global_by_family"] = {k: summarize_group(v) for k, v in sorted(grp(lambda r: (r["W"], r["family"])).items(), key=lambda t: str(t[0]))} if False else \
    {f"{k[0]}-{k[1]}": summarize_group(v) for k, v in sorted(grp(lambda r: (r["W"], r["family"])).items())}
S["global_all"] = summarize_group(G)
# scene level: one image per scene (reduce intra-scene correlation): per-scene median of reliable shifts
sc = {}
for x in G:
    if x.get("rel"):
        sc.setdefault(x["r"]["scene"], []).append((x["r"]["g"]["ncc"]["sx_in"], x["r"]["g"]["ncc"]["sy_in"]))
scm = np.array([[np.median([a for a, b in v]), np.median([b for a, b in v])] for v in sc.values()])
S["global_scene_level"] = {"n_scenes_with_reliable": len(sc), "n_scenes_total": len({r["scene"] for r in rows}),
                           "sx_in": pct(scm[:, 0]), "sy_in": pct(scm[:, 1]),
                           "frac_axis_gt80": float(np.mean((np.abs(scm[:, 0]) > 80) | (np.abs(scm[:, 1]) > 80)))}
# within-scene consistency (std of reliable shifts, scenes with >=3 reliable images)
wsd = [np.hypot(np.std([a for a, b in v]), np.std([b for a, b in v])) for v in sc.values() if len(v) >= 3]
S["global_within_scene_sd_in"] = {"n_scenes": len(wsd), **pct(wsd, (50, 90))}

# method agreement among reliable images
agree = {}
for nm in ("mind", "pc"):
    d = [math.hypot(x["r"]["g"]["ncc"]["sx_in"] - x["r"]["g"][nm]["sx_in"], x["r"]["g"]["ncc"]["sy_in"] - x["r"]["g"][nm]["sy_in"])
         for x in G if x.get("rel") and x["r"]["g"].get(nm) and "sx_in" in x["r"]["g"][nm]]
    agree[nm] = {"n": len(d), **pct(d, (50, 90, 99))}
ed = [math.hypot(x["r"]["g"]["ncc"]["sx_in"] - x["r"]["g"]["ecc"]["center_sx_in"], x["r"]["g"]["ncc"]["sy_in"] - x["r"]["g"]["ecc"]["center_sy_in"])
      for x in G if x.get("rel") and "center_sx_in" in (x["r"]["g"].get("ecc") or {})]
agree["ecc_center"] = {"n": len(ed), **pct(ed, (50, 90, 99))}
S["method_agreement_reliable"] = agree

# affine (ECC) parameters among reliable images with decent cc
aff = [x["r"]["g"]["ecc"] for x in G if x.get("rel") and "scale_x" in (x["r"]["g"].get("ecc") or {})]
S["ecc_affine"] = {"n": len(aff), "cc_aff": pct([a["cc_aff"] for a in aff]), "cc_trans": pct([a["cc_trans"] for a in aff if a["cc_trans"] == a["cc_trans"]]),
                   "scale_x": pct([a["scale_x"] for a in aff]), "scale_y": pct([a["scale_y"] for a in aff]),
                   "rot_deg": pct([a["rot_deg"] for a in aff]),
                   "nonuniform_o_px": pct([a["nonuniform_o"] for a in aff], (50, 90, 99)),
                   "scale_xy_ratio": pct([a["scale_x"] / a["scale_y"] for a in aff]),
                   "frac_|scale-1|>0.02": float(np.mean([abs(a["scale_x"] - 1) > 0.02 or abs(a["scale_y"] - 1) > 0.02 for a in aff])),
                   "frac_|rot|>0.5deg": float(np.mean([abs(a["rot_deg"]) > 0.5 for a in aff]))}
S["ecc_affine_caveat"] = "ECC cc is low on cross-spectral gradients; affine params only meaningful where cc_aff clearly > null; see ecc_cc_null"
nulls_e = []  # no ECC on null; note

# ---------------------------------------------------------------- effective IR area
vf = np.array([r["g"]["valid_frac_full"] for r in rows])
S["ir_valid_area"] = {"all": pct(vf, (1, 5, 25, 50, 75, 95)), "frac_imgs_lt90": float(np.mean(vf < .9)), "frac_imgs_lt75": float(np.mean(vf < .75)),
                      "by_size": {str(W): pct([r["g"]["valid_frac_full"] for r in rows if r["W"] == W], (5, 50, 95)) for W in (1920, 640)},
                      "by_family": {f"{W}-{f}": pct([r["g"]["valid_frac_full"] for r in rows if (r["W"], r["family"]) == (W, f)], (5, 50, 95))
                                    for (W, f) in sorted({(r["W"], r["family"]) for r in rows})}}
bbs = [r["g"]["valid_bbox"] for r in rows if r["g"]["valid_bbox"]]
Ws = [r["W"] for r in rows if r["g"]["valid_bbox"]]
Hs = [r["H"] for r in rows if r["g"]["valid_bbox"]]
S["ir_valid_area"]["bbox_left_margin_frac_w"] = pct([b[0] / w for b, w in zip(bbs, Ws)], (50, 90, 99))
S["ir_valid_area"]["bbox_right_margin_frac_w"] = pct([1 - b[2] / w for b, w in zip(bbs, Ws)], (50, 90, 99))
S["ir_valid_area"]["bbox_top_margin_frac_h"] = pct([b[1] / h for b, h in zip(bbs, Hs)], (50, 90, 99))
S["ir_valid_area"]["bbox_bottom_margin_frac_h"] = pct([1 - b[3] / h for b, h in zip(bbs, Hs)], (50, 90, 99))
# relation between valid area and global reliability
relvf = np.array([r["g"]["valid_frac_full"] for r, x in zip(rows, G) if x.get("rel")])
S["ir_valid_area"]["valid_frac_among_reliable_global"] = pct(relvf, (5, 50, 95)) if relvf.size else {}
# fraction of GT boxes whose center falls into IR-invalid area (gray<=8 after closing): use valid_bbox only (coarse)
cnt = tot = 0
for r in rows:
    bb = r["g"]["valid_bbox"]
    for b in INV[r["stem"]]["boxes"]:
        tot += 1
        cx, cy = b[1] * r["W"], b[2] * r["H"]
        if bb is None or not (bb[0] <= cx <= bb[2] and bb[1] <= cy <= bb[3]):
            cnt += 1
S["ir_valid_area"]["gt_center_outside_valid_bbox"] = {"n": cnt, "of": tot, "frac": cnt / tot}

# ---------------------------------------------------------------- local (target-level)
LL = [(r, l) for r in rows for l in r.get("local", [])]
NL = [(r, l) for r in rows for l in r.get("null_local", [])]
S["local_counts"] = {"images": sum(1 for r in rows if "local" in r), "boxes_attempted": len(LL), "null_boxes": len(NL),
                     "status": {k: sum(1 for _, l in LL if l["status"] == k) for k in {l["status"] for _, l in LL}}}

# size bins by sqrt(w*h) in INPUT px
BINS = [(0, 24, "tiny<24"), (24, 48, "24-48"), (48, 96, "48-96"), (96, 192, "96-192"), (192, 1e9, ">=192")]
def sbin(s):
    for a, b, n in BINS:
        if a <= s < b: return n


def lgate_params():
    """per-size-bin gate calibrated on null_local peaks."""
    gates = {}
    for a, b, n in BINS:
        nn = [l for _, l in NL if l["status"] == "ok" and a <= l["size_in"] < b]
        rr = [l for _, l in LL if l["status"] == "ok" and a <= l["size_in"] < b]
        if len(nn) < 8:
            gates[n] = None; continue
        pe = np.array([l["peak"] for l in nn])
        thr = float(np.quantile(pe, 1 - NULL_FA)) if len(nn) >= 50 else float(pe.max())
        gates[n] = {"null_n": len(nn), "peak_thr": max(thr, 0.15), "null_peak_p50": float(np.median(pe)), "null_peak_p95": float(np.quantile(pe, .95)),
                    "real_n": len(rr), "real_peak_p50": float(np.median([l["peak"] for l in rr])) if rr else None}
    return gates


LG = lgate_params()
S["local_gate_by_size"] = LG


def lrel(l, gate_scale=1.0):
    if l["status"] != "ok" or l.get("boundary"):
        return False
    g = LG.get(sbin(l["size_in"]))
    if not g:
        return False
    return l["peak"] >= g["peak_thr"] * gate_scale and (l["peak"] - l["second"]) >= 0.02


S["local_null_false_accept_by_size"] = {n: float(np.mean([lrel(l) for _, l in NL if sbin(l["size_in"]) == n]) if [1 for _, l in NL if sbin(l["size_in"]) == n] else float("nan")) for _, _, n in BINS}
rel_all = [(r, l) for r, l in LL if lrel(l)]
S["local_reliable"] = {"n": len(rel_all), "of": len(LL), "frac": len(rel_all) / max(len(LL), 1),
                       "by_size": {n: {"n": sum(1 for r, l in LL if sbin(l["size_in"]) == n), "rel": sum(1 for r, l in rel_all if sbin(l["size_in"]) == n)} for _, _, n in BINS},
                       "by_class": {str(c): {"n": sum(1 for r, l in LL if l["cls"] == c), "rel": sum(1 for r, l in rel_all if l["cls"] == c)} for c in range(12)},
                       "by_size_W": {f"{W}": {"n": sum(1 for r, l in LL if r["W"] == W), "rel": sum(1 for r, l in rel_all if r["W"] == W)} for W in (1920, 640)}}


def dist(items, fn=None):
    if not items: return {"n": 0}
    sx = np.array([l["sx_in"] for r, l in items]); sy = np.array([l["sy_in"] for r, l in items])
    mag = np.hypot(sx, sy)
    return {"n": len(items), "sx_in": pct(sx), "sy_in": pct(sy), "mag_in": pct(mag, (50, 90, 99)),
            "frac_axis_gt80": float(np.mean((np.abs(sx) > 80) | (np.abs(sy) > 80))),
            "frac_axis_gt40": float(np.mean((np.abs(sx) > 40) | (np.abs(sy) > 40))),
            "frac_axis_gt16": float(np.mean((np.abs(sx) > 16) | (np.abs(sy) > 16))),
            "frac_sx_gt80": float(np.mean(np.abs(sx) > 80))}


S["local_shift_all_reliable"] = dist(rel_all)
S["local_shift_by_size"] = {n: dist([(r, l) for r, l in rel_all if sbin(l["size_in"]) == n]) for _, _, n in BINS}
S["local_shift_by_class"] = {str(c): dist([(r, l) for r, l in rel_all if l["cls"] == c]) for c in range(12)}
S["local_shift_by_W"] = {str(W): dist([(r, l) for r, l in rel_all if r["W"] == W]) for W in (1920, 640)}
S["local_shift_by_family"] = {f"{W}-{f}": dist([(r, l) for r, l in rel_all if (r["W"], r["family"]) == (W, f)]) for (W, f) in sorted({(r["W"], r["family"]) for r in rows})}

# residual: local - global (only for images whose global is reliable AND local reliable)
res = []
for r, l in rel_all:
    g = r["g"]
    if gate_g(g, TP, TM) if ok_g(g) else False:
        res.append((l["sx_in"] - g["ncc"]["sx_in"], l["sy_in"] - g["ncc"]["sy_in"], l, r))
S["local_minus_global"] = {"n": len(res), "abs_sx": pct([abs(a) for a, b, _, _ in res], (50, 75, 90, 99)),
                           "abs_sy": pct([abs(b) for a, b, _, _ in res], (50, 75, 90, 99)),
                           "mag": pct([math.hypot(a, b) for a, b, _, _ in res], (50, 75, 90, 99)),
                           "frac_mag_gt16": float(np.mean([math.hypot(a, b) > 16 for a, b, _, _ in res])) if res else None,
                           "frac_mag_gt40": float(np.mean([math.hypot(a, b) > 40 for a, b, _, _ in res])) if res else None}
# within-image local spread (images with >=2 reliable boxes): max pairwise distance
spread = []
byimg = {}
for r, l in rel_all:
    byimg.setdefault(r["stem"], []).append(l)
for st, ls in byimg.items():
    if len(ls) >= 2:
        pts = np.array([[l["sx_in"], l["sy_in"]] for l in ls])
        d = max(np.hypot(*(pts[i] - pts[j])) for i in range(len(pts)) for j in range(i + 1, len(pts)))
        spread.append(d)
S["local_within_image_spread_in"] = {"n_images": len(spread), **pct(spread, (50, 75, 90, 99)), "frac_gt16": float(np.mean(np.array(spread) > 16)) if spread else None}

# sensitivity of exceedance to gate strictness (x1.0, x1.3, x1.6 of null-calibrated threshold)
sens = {}
for sc_ in (1.0, 1.3, 1.6):
    it = [(r, l) for r, l in LL if lrel(l, sc_)]
    d = dist(it)
    sens[str(sc_)] = {"n": len(it), "frac_axis_gt80": d.get("frac_axis_gt80"), "frac_axis_gt16": d.get("frac_axis_gt16"), "mag_med": d.get("mag_in", {}).get("p50")}
S["local_gate_sensitivity"] = sens

# null controls: how often would the *null* look like a >80 shift (false-accepted nulls)
nacc = [(r, l) for r, l in NL if lrel(l)]
S["local_null_accepted"] = {"n": len(nacc), "of": len(NL), "frac_axis_gt80_of_accepted": float(np.mean([(abs(l["sx_in"]) > 80 or abs(l["sy_in"]) > 80) for r, l in nacc])) if nacc else None}

# ---------------------------------------------------------------- the R19 case
c376 = [r for r in rows if r["stem"] == "00000376"]
if c376:
    r = c376[0]; g = r["g"]
    S["case_00000376"] = {"global_ncc": g["ncc"], "global_mind": g["mind"], "ecc": {k: v for k, v in (g.get("ecc") or {}).items() if k != "corner_disp_o"},
                          "reliable_global": bool(ok_g(g) and gate_g(g, TP, TM)),
                          "local": r.get("local"), "has_local": "local" in r, "n_boxes": r["n_boxes"],
                          "uav_boxes": [b for b in INV["00000376"]["boxes"] if b[0] == 10]}

json.dump(S, open(out / "summary.json", "w"), indent=1, default=float)

# per-item tables
with open(out / "global_items.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["stem", "scene", "family", "W", "H", "valid_frac", "ncc_sx_in", "ncc_sy_in", "peak", "second", "psr", "boundary", "mind_sx_in", "mind_sy_in",
                                    "pc_sx_in", "pc_sy_in", "ecc_cc", "ecc_scale_x", "ecc_scale_y", "ecc_rot", "reliable"])
    for x in G:
        r = x["r"]; g = r["g"]
        if not x["ok"]:
            w.writerow([r["stem"], r["scene"], r["family"], r["W"], r["H"], g["valid_frac_full"]] + [""] * 14 + [0]); continue
        n, m, pcv, e = g["ncc"], g["mind"], g.get("pc") or {}, g.get("ecc") or {}
        w.writerow([r["stem"], r["scene"], r["family"], r["W"], r["H"], round(g["valid_frac_full"], 4), round(n["sx_in"], 2), round(n["sy_in"], 2), round(n["peak"], 4),
                    round(n["second"], 4), round(n["psr"], 2), int(n["boundary"]), round(m["sx_in"], 2), round(m["sy_in"], 2), round(pcv.get("sx_in", float("nan")), 2),
                    round(pcv.get("sy_in", float("nan")), 2), e.get("cc_aff", ""), e.get("scale_x", ""), e.get("scale_y", ""), e.get("rot_deg", ""), int(x["rel"])])
with open(out / "local_items.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["stem", "scene", "family", "W", "cls", "size_in", "status", "sx_in", "sy_in", "peak", "second", "psr", "boundary", "reliable", "is_null"])
    for tag, it in ((0, LL), (1, NL)):
        for r, l in it:
            w.writerow([r["stem"], r["scene"], r["family"], r["W"], l["cls"], round(l["size_in"], 1), l["status"], round(l.get("sx_in", float("nan")), 2),
                        round(l.get("sy_in", float("nan")), 2), round(l.get("peak", float("nan")), 4), round(l.get("second", float("nan")), 4), round(l.get("psr", float("nan")), 2),
                        int(l.get("boundary", 0)), int(lrel(l)), tag])
print(json.dumps({k: S[k] for k in ("n_total", "n_error", "global_gate", "global", "global_all", "local_counts", "local_reliable")}, indent=1, default=float)[:6000])
