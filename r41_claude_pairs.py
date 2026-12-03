"""R41 (Claude) supplement: clean H600 redundancy baseline between same-family trajectories and other parents.
Read-only CPU. Run with the helper functions of r41_claude_attribution.py prepended (see report):
  sed '/^if __name__/,$d' r41_claude_attribution.py r41_claude_pairs.py | ssh tianxuan "& '...fusion\\python.exe' -W ignore -"
"""
PAIR_OUT = f"{OUT}/pairs.json"


def pairs_main():
    index, stems = P.manifest_context()
    truth, _ = P.health_truth(index, stems)
    tarr = [(np.array([b.category for b in truth[s]], int), np.array([b.xyxy for b in truth[s]], float).reshape(-1, 4))
            for s in stems]
    hb, _ = load_split(H600, stems)
    names = list(hb)
    res = dict(images=len(stems), note="H600; Full is trained on these images (contaminated); all others are Train1400 or external")
    res["agree_90"] = {}
    res["agree_75"] = {}
    for a in names:
        for b in names:
            if a == b:
                continue
            v = agree_arrays(hb[a], hb[b])
            res["agree_75"][f"{a}->{b}"] = float(v[:, 2].sum() / v[:, 0].sum())
            res["agree_90"][f"{a}->{b}"] = float(v[:, 3].sum() / v[:, 0].sum())

    def q_all(rows):
        out = []
        for (c, xy, s), (gc, gxy) in zip(rows, tarr):
            if len(gc) == 0:
                out.append(np.zeros(0)); continue
            out.append((iou_m(gxy, xy) * (gc[:, None] == c[None, :])).max(1) if len(c) else np.zeros(len(gc)))
        return out
    q = {k: q_all(v) for k, v in hb.items()}
    n_gt = sum(len(x) for x in q["oldX"])

    def cnt(f):
        return int(sum(f(i).sum() for i in range(len(stems))))
    res["n_gt"] = n_gt
    res["gain_vs_oldX"] = {}
    res["gain_vs_pool_oldX_R6_R7"] = {}
    for t in (.75, .9, .95):
        for b in ("Best93" if False else "oldXbest93", "R33", "R6", "R7", "Full"):
            g = cnt(lambda i: (q[b][i] >= t) & (q["oldX"][i] < t))
            l = cnt(lambda i: (q["oldX"][i] >= t) & (q[b][i] < t))
            res["gain_vs_oldX"][f"{b}@{t}"] = dict(new=g, lost=l)
            pool = lambda i: np.maximum.reduce([q["oldX"][i], q["R6"][i], q["R7"][i]]) if len(q["oldX"][i]) else q["oldX"][i]
            if b in ("oldXbest93", "R33", "Full"):
                g2 = cnt(lambda i: (q[b][i] >= t) & (pool(i) < t))
                res["gain_vs_pool_oldX_R6_R7"][f"{b}@{t}"] = dict(new=g2)
        res["gain_vs_oldX"][f"coverage_oldX@{t}"] = cnt(lambda i: q["oldX"][i] >= t)
        res["gain_vs_pool_oldX_R6_R7"][f"coverage_pool@{t}"] = cnt(lambda i: pool(i) >= t)
    # Full coverage by size on H600 (training-image), for the bottleneck question
    import r15_score as _P
    dims = json.load(open("runs/val/mmd-r9b/joint-v1/dimensions.json"))
    size = {}
    for name in ("oldX", "R33", "Full"):
        acc = {b: [0, 0, 0] for b in ("small", "medium", "large")}
        for stem, qq, (gc, gxy) in zip(stems, q[name], tarr):
            w, h = dims[stem]
            area = (gxy[:, 2] - gxy[:, 0]) * w * (gxy[:, 3] - gxy[:, 1]) * h
            for b, m in (("small", area < 32 ** 2), ("medium", (area >= 32 ** 2) & (area < 96 ** 2)), ("large", area >= 96 ** 2)):
                acc[b][0] += int(m.sum()); acc[b][1] += int(((qq >= .9) & m).sum()); acc[b][2] += int(((qq >= .75) & m).sum())
        size[name] = acc
    res["size_cov_[n,>=.9,>=.75]"] = size
    json.dump(res, open(PAIR_OUT, "w"), indent=1)
    print("OK", PAIR_OUT, round(time.time() - T0, 1), "s")


pairs_main()
