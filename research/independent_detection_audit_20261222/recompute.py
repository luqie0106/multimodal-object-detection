"""Rebuild only aggregate audit arithmetic. Run inside a clone with the listed commits.
Default output is CSV on stdout. --check verifies the accompanying CSV. No writes.
No model loading, prediction replay, network access or access to evaluation images.
"""
import csv
import io
import json
from math import sqrt
from pathlib import Path
from statistics import mean, median
import subprocess
import sys

SOURCES = {
    "panel": ("f488eb429e2df7c1f77819466723fabfbba88da8", "research/h600_evidence_attribution_20261221/class_ap.tsv"),
    "cases": ("f488eb429e2df7c1f77819466723fabfbba88da8", "research/h600_evidence_attribution_20261221/cohorts.tsv"),
    "yolo": ("e3ab2a18798f88de0c51386740f520b7285ae07c", "docs/evidence/yolo26m-p2-special-20261220/class-ap.csv"),
    "r31": ("8834ce8268ff6cf7da3a93c692ed0c659f19b128", "docs/evidence/r31_codex/class_deltas.json"),
    "support": ("8834ce8268ff6cf7da3a93c692ed0c659f19b128", "docs/evidence/sensor-scale-20261221/novel.json"),
    "hires": ("f1a4c1425782368373459a80cd6d90c84b97fea8", "research/highres_fixed_routes/result.json"),
    "mtpd": ("5bc23a8cf5ced7e500161c0c89ef475db5ebadbc", "research/mtpd_ee_resume/terminal-aggregate.json"),
    "omdet": ("4d4bfc85bd1ecff0a38688e04758402acd8f631a", "research/dot62-independent-native-20261222/omdet/evidence/h600-mature-dual.json"),
    "background": ("cab22c57db74b7687f7a8a85a22ba3be099da22b", "docs/evidence/p2-swapguard-20261221/formal-aggregate.json"),
    "replay": ("095653d68e14e2000dc802ea6cbe2ec55986ec63", "docs/evidence/dot62-q-spatial-h600-20261221/aggregate.json"),
    "detail": ("0cc1bbb1f037cef77bbd23e0b8053f9ea31769a7", "research/dot_d_spatial_20261221/final-aggregate/scores.json"),
    "ordinal": ("8a78e91798b11129763e54d0254831cdcfde7731", "docs/evidence/dot-astra62-depth-ordinal-20261221/official-score.json"),
    "relation": ("e27fe65683f8f08777363ae693c00f53daf95078", "research/dot_astra62_depth_relation_20261221/formal339-aggregate.json"),
    "detic": ("a1ad59a9df40729f80abed2efb0ecfc530ff3915", "research/detic-zero-h600-20261222/AGGREGATE.json"),
    "recipe": ("3e10eb7ea88377cbc3be47003cc1633bcf32d076", "docs/evidence/dot-astra62-exact250-h600-20261221/SCORES.json"),
    "erase": ("0af28f7d5bf59b1beeb2c7600375730e7ece8deb", "research/mask-part-occlusion-20261221/MASK_338_AGGREGATES.json"),
    "owl": ("789816db7ec7ffb7883d698a3fd62207bab77bd8", "research/owl-modern-h600-20261222/AGGREGATE.json"),
    "q11": ("b987b24790d9fc732137e5184b648a4ada20e64d", "research/q-e11-followup-20261222/E11-recovered-aggregate.json"),
    "fst": ("2fd7a8c05a4ff9bdfe353c735eee7d4250c05234", "research/sensor_fst_h600_20261221/FST_AGGREGATES.tsv"),
    "region": ("5efa0503f2e2848aa3d704bc923fda50566a8293", "research/codex_new_boxes_1222/evidence/region-score.json"),
    "parts": ("68739a11572eb3976463c1b84ca9726343cd64d1", "research/astra_field_1222/evidence/out/partsH/pool/summary.json"),
    "cond": ("68739a11572eb3976463c1b84ca9726343cd64d1", "research/astra_field_1222/evidence/out/conditionalH/pool/summary.json"),
    "ir": ("c1676f44c50199d0b13f4d943d2aa5bf6e73330d", "research/astra_field_1222/evidence/out/irH/pool/summary.json"),
    "jit": ("68739a11572eb3976463c1b84ca9726343cd64d1", "research/astra_field_1222/evidence/out/H/fit-5.json"),
    "alloc": ("68739a11572eb3976463c1b84ca9726343cd64d1", "research/astra_field_1222/evidence/out/conditionalH/targets.json"),
    "joint": ("68739a11572eb3976463c1b84ca9726343cd64d1", "research/astra_field_1222/evidence/out/intersections.json"),
    "tri": ("68739a11572eb3976463c1b84ca9726343cd64d1", "research/astra_field_1222/evidence/out/concentration.json"),
}

POOLS = ("P2E2", "P13E2")
CLASSES = ("person", "boat", "animal", "seat", "sign", "bicycle",
           "car", "ball", "light", "garbage can", "uav", "tricycle")
EPS = 1e-7


def read(key):
    rev, path = SOURCES[key]
    return subprocess.check_output(["git", "show", f"{rev}:{path}"]).decode("utf-8")


def log(*args):
    print(*args, file=sys.stderr)


def main():
    raw = {k: read(k) for k in SOURCES}
    data = {k: json.loads(v) for k, v in raw.items() if SOURCES[k][1].endswith(".json")}

    def table(key):
        sep = "," if key == "yolo" else "\t"
        return csv.DictReader(io.StringIO(raw[key]), delimiter=sep)

    scores = {}
    for key in ("region", "parts", "cond", "ir"):
        for name, row in data[key]["scores"].items():
            if name in scores:
                assert scores[name] == row, (name, key)
            scores[name] = row
            assert abs(mean(row["by_class_pct"]) - row["pct"][0]) < EPS
            assert abs(mean(row["pct"][1:]) - row["pct"][0]) < EPS
    assert len(scores) == 44
    rows = {}

    def emit(panel, pool, arm, source, values, expected=None, novel=None, native=None, newnative=None):
        k = (panel, pool, arm)
        assert k not in rows and set(values) == set(CLASSES)
        v = [values[n] for n in CLASSES]
        delta = mean(v)
        if expected is not None:
            assert abs(delta - expected) < EPS, (k, delta, expected)
        rows[k] = [source, delta, novel, native, newnative,
                   delta - v[8]/12, delta - (v[8]+v[11])/12, *v]

    def diff(x, y):
        return {n: x[n]-y[n] for n in CLASSES}

    for p in POOLS:
        a = scores[p+"-A"]
        base = dict(zip(CLASSES, a["by_class_pct"], strict=True))
        hist = {}
        for r in table("panel"):
            if r["pool"] == p:
                hist.setdefault(r["endpoint"], {})[r["class"]] = float(r["delta_ap50_95_pp"])
        assert len(hist) == 13
        for k, v in hist.items():
            emit("append", p, k, "panel", v, novel=(
                scores[p+"-F"]["novel_pct"][0]-a["novel_pct"][0] if k == "mask-e5" else None))
        for key, names in (("region", ("F","GT","GS","CT","CS")), ("parts", ("J","D","K","Y")),
                           ("cond", ("N","Q")), ("ir", ("OV","OI","OM"))):
            for k in names:
                r = data[key]["scores"][p+"-"+k]
                v = diff(dict(zip(CLASSES, r["by_class_pct"], strict=True)), base)
                if k == "F":
                    assert max(map(abs, diff(v, hist["mask-e5"]).values())) < EPS
                    continue
                emit("append", p, k, key, v, r["pct"][0]-a["pct"][0], r["novel_pct"][0]-a["novel_pct"][0])
        for key in ("owl","detic","omdet"):
            r = data[key]["pools"][p]
            assert abs(r["ref_pct"][0]-a["pct"][0]) < EPS
            emit("append", p, key, key, r["classes"], r["delta_pp"][0], r["novel_delta_pp"][0])
            for c in ("light","uav","tricycle"):
                log(key, p, c, "gain/loss/strict overlap", [sum(g[n]["by_class"][c]
                    for g in r["source_geometry_and_realization"].values())
                    for n in ("all_final_gain","all_final_loss","raw_and_final_gain")])
        for k, v in data["erase"]["pools"][p].items():
            emit("append", p, "338-"+k, "erase", v["by_class_pp"], v["increment_pp"], v["novel_increment_pp"])
        for k in ("C","S","T"):
            v = data["relation"]["pools"][p]["arms"][k]
            emit("append", p, "339-"+k, "relation", diff(v["per_class_pct"], base),
                 v["mAP_pct"]-a["pct"][0], v["new145_pct"][0]-a["novel_pct"][0])
        for k in ("F","S","T"):
            v = {r["class"]: float(r["value"]) for r in table("fst")
                 if r["pool"] == p and r["section"] == "append" and r["arm_or_contrast"] == k
                 and r["metric"] == "delta_vs_A_pp" and r["class"] in CLASSES and r["IoU"] == "50–95"}
            emit("append", p, "FST-"+k, "fst", v)
        for k in ("A","p2_e20","stock_e20","p2_e40","stock_e40"):
            v = {r["class"]: float(r["AP50-95_pct"]) for r in table("yolo")
                 if r["stage"] == p and r["arm"] == k}
            if k == "A":
                assert max(map(abs, diff(v, base).values())) < EPS
            else:
                emit("append", p, k, "yolo", diff(v, base))

        # Keep the ordinary continuation just once. E11 has no equal-dose ordinary arm.
        for source, names in (("background", ("O","I","X")), ("replay", ("Q-T","Q-S")),
                              ("detail", ("T","S")), ("ordinal", ("T","S")), ("q11", ("Q-T","Q-S"))):
            for place in (p, "native"):
                def get(key):
                    d = data[key]
                    return (d["native"] if place == "native" else d["pools"][place])["scores"]
                ss = get(source)
                for ref in ("O","E10"):
                    for field in ("mAP_pct","by_iou_pct","classes_pct","novel_pct"):
                        assert ss[ref][field] == get("background")[ref][field]
            ss = data[source]["pools"][p]["scores"]
            ns = data[source]["native"]["scores"]
            for k in names:
                for ref in (("E10",) if k == "O" or source == "q11" else ("E10","O")):
                    x, y = ss[k], ss[ref]
                    emit("H2-vs-"+ref, p, source+"-"+k, source, diff(x["classes_pct"],y["classes_pct"]),
                         x["mAP_pct"]-y["mAP_pct"], x["novel_pct"][0]-y["novel_pct"][0],
                         ns[k]["mAP_pct"]-ns[ref]["mAP_pct"], ns[k]["novel_pct"][0]-ns[ref]["novel_pct"][0])
        for x,y in (("K","F"), ("K","Y"), ("J","D"), ("CT","CS"), ("GT","GS"), ("N","Q"), ("OI","OV"), ("OI","OM")):
            l, r = scores[p+"-"+x], scores[p+"-"+y]
            d = l["pct"][0]-r["pct"][0]
            log(p,x,y,"total, outside tricycle, novel", d,
                d-(l["by_class_pct"][-1]-r["by_class_pct"][-1])/12, l["novel_pct"][0]-r["novel_pct"][0])
        assert data["support"]["E5"]["classes"]["tricycle"]["novel"]["n"] == 0
        log(p, "common support", (12*a["pct"][0]-a["by_class_pct"][-1])/11, 12*a["novel_pct"][0]/11)
        tri = [r for r in table("cases") if r["pool"]==p and r["class"]=="tricycle"]
        assert len(tri) == 65 and all(int(t["gained_GT"])+int(t["lost_GT"]) == 0 for t in tri)
        v = data["hires"]["pools"][p]
        vec = [a-b for a,b in zip(v["arms"]["replace_xfinal4"]["per_class"][11],
                                   v["ref"]["per_class"][11], strict=True)]
        log(p, "1280 tricycle .75+.80, all", sum(vec[5:7])/120, sum(vec)/120)
        for name in ("N","Q"):
            z = data["joint"][p][name]
            log(p, name, "all ten GT-threshold events", {k:sum(v) for k,v in z.items()})
        assert data["tri"]["pools"][p]["K"]["gained"] == [0]*9+[1]

    for panel, size in (("append",42),("H2-vs-E10",11),("H2-vs-O",8)):
        arms = sorted(k for tag,p,k in rows if tag == panel and p == POOLS[0])
        assert len(arms)==size
        log(panel, "positive in both pools, total / ex-light / ex-light-tricycle", [
            sum(all(rows[panel,p,k][j]>EPS for p in POOLS) for k in arms) for j in (1,5,6)])
        for j,c in enumerate(CLASSES):
            ds = [[rows[panel,p,k][7+j] for k in arms] for p in POOLS]
            log(panel,c,[(sum(x>EPS for x in v),round(median(v),5)) for v in ds],
                "opposite",sum(abs(x)>EPS and abs(y)>EPS and x*y<0 for x,y in zip(*ds)))
    # Descriptive similarity, not a null model or 29 independent replicates.
    # Remove each arm's level first, then use class medians in the original 13.
    pairs = [("GT", "GS"), ("CT", "CS"), ("J", "D"), ("K", "Y"), ("N", "Q"),
             ("OI", "OV"), ("OI", "OM"), ("338-T", "338-R"), ("339-T", "339-S"),
             ("FST-T", "FST-S"), ("p2_e20", "stock_e20"), ("p2_e40", "stock_e40")]

    def center(x):
        mu = mean(x)
        return [t - mu for t in x]

    for p in POOLS:
        for omit in ((), ("tricycle", "light")):
            vectors = {k: center([v[7+i] for i, c in enumerate(CLASSES) if c not in omit])
                       for (tag, pool, k), v in rows.items() if tag == "append" and pool == p}
            fit = [v for k, v in vectors.items() if rows["append", p, k][0] == "panel"]
            rest = {k: v for k, v in vectors.items() if rows["append", p, k][0] != "panel"}
            assert len(fit) == 13 and len(rest) == 29
            prototype = center([median(col) for col in zip(*fit, strict=True)])
            paired = {a+"-"+b: [x-y for x, y in zip(rest[a], rest[b], strict=True)] for a, b in pairs}
            for group, vecs in (("other append", rest), ("pair differences", paired)):
                cs = {k: sum(x*y for x, y in zip(v, prototype, strict=True)) /
                      sqrt(sum(x*x for x in v)*sum(y*y for y in prototype)) for k, v in vecs.items()}
                log(p, "omit", omit, group, "positive / count, median, median absolute",
                    sum(t > 0 for t in cs.values()), len(cs), median(cs.values()),
                    median(map(abs, cs.values())))
                if group == "other append" and not omit:
                    assert sum(t > 0 for t in cs.values()) == 28
                    log(p, "exceptions", {k: c for k, c in cs.items() if c <= 0})

    # Shared-clock and append checks in sections 2.1, 2.2 and 2.4.
    for p in POOLS:
        paired = [(k, v) for (tag, pool, k), v in rows.items() if tag == "H2-vs-O" and pool == p]
        assert len(paired) == 8
        assert all(v[2] > EPS and v[4] < -EPS for _, v in paired)
        assert all(rows["H2-vs-E10", "P2E2", k][2] < -EPS for k, _ in paired)
    legacy = ("oiv7-e3", "coco-e3", "mask-e5", "sparse-u3500", "sabl-e5", "owl",
              "detic", "omdet", "FST-F", "p2_e40", "stock_e40")
    assert all(rows["append", "P2E2", k][7+11] > EPS and
               rows["append", "P13E2", k][7+9] < -EPS for k in legacy)
    full = data["recipe"]["overall"]["all"]["scores"]
    assert all(full["C"]["per_class"][c]["AP50-95"] <
               full["REF"]["per_class"][c]["AP50-95"] for c in CLASSES)
    for name, block in data["recipe"]["overall"].items():
        ref = block["scores"]["REF"]
        log("recipe", name, "common support", (12*ref["mAP50-95"]-ref["per_class"]["tricycle"]["AP50-95"])*100/11)
    for l,r in (("Add-Best","Add-best-prev"),("Add-Final","Add-final-prev"),("Consensus-Real","Consensus-Zero")):
        u = data["r31"]
        v = [u[l][k]["AP50-95"]-u[r][k]["AP50-95"] for k in CLASSES]
        log(l,r,"all, light+car contribution",mean(v),(v[6]+v[8])/12)
    g = [t for e in data["jit"]["history"] for t in e["gradient"]]
    log("J gradient samples, median ratio, median cos, conflicts",len(g),median(x/y for x,y,_ in g),
        median(t[2] for t in g),sum(t[2]<0 for t in g))
    z = data["alloc"]
    log("N labels, per-class, overlap",sum(z["missing_counts"][1:]),z["missing_counts"][1:],z["overlap"])
    log("MTPD box ratios", [e["epoch_coverage"]["median_weighted_kd_native_norm_ratio"]
        for a in data["mtpd"]["per_arm"].values() for e in a["epochs"].values()])
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(["comparison","pool","arm","source","map_pp","new145_pp","H2_native_pp","H2_native_new145_pp",
                "ex_light_over12","ex_light_tri_over12",*CLASSES])
    for (tag,p,k),v in sorted(rows.items()):
        w.writerow([tag,p,k,v[0],*["" if x is None else f"{x if abs(x)>EPS else 0:.8f}" for x in v[1:]]])
    assert len(rows)==122
    if sys.argv[1:]==["--check"]:
        assert out.getvalue()==Path(__file__).with_name("effects.csv").read_text(encoding="utf-8")
        log("Verified 122 aggregate contrasts")
    else:
        sys.stdout.write(out.getvalue())


if __name__=="__main__":
    main()
