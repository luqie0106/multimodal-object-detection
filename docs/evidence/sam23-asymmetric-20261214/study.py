"""CPU only, from the original S3 working environment. See protocol.md."""
import os
import sys
from pathlib import Path
from itertools import product
import numpy as np
import s3 as S

G = S.G
C, V, R, B = G.setup(os.environ['SAMG1'])
import r15_score as P
import r38_r39_evaluate as E
import e05_competition_eval as U

P.configure_cpu_environment()
HERE = Path(__file__).resolve().parent
root = Path.cwd()
study = root / 'runs/research'
stage, pool = sys.argv[1:]
out = HERE / stage / pool
source = study / 'kiro-s3'
history = P.read(source / 's3-h600/report.json')
g1 = C.load_protocol()
spec, stems, _, dims, scenes, fold = C.h600(root, g1)
shared = B.shared_flags(Path(os.environ['SCENE_GROUPS']), stems, root)
assert len(set(scenes.values())) == len(set(zip(scenes.values(), [fold[s] for s in scenes])))
truth = C.truth(root, spec, stems)
s0 = C.load_source(root, g1['sources'][pool], stems)
bankfile = Path(B.parse_pairs(os.environ['SCORE_BANK'])[pool])
assert C.sha(bankfile) == history['score_bank_sha256'][pool]
bank = E.unpack(P.read(bankfile))
weights = C.scene_draws(stems, scenes, 600, 20261207)
keys = G.KEYS
MAP = keys[0]
hg = (.03, .5, .995)


def load(directory):
    assert set(C.stage_stems(directory, 'full')) == set(stems)
    return {s: C.read_evidence(directory, s, {pool: s0}, dims[s])[pool] for s in stems}


v2 = load(study / 'sam-geometry-20261212/evidence')
v3 = load(source / 'evidence')
ref0 = {s: R.apply_rows(s0[s], v2[s], dims[s], {'intensity': .33})[0] for s in stems}
maps, basis = B.score_maps(ref0, s0, bank, stems)
assert basis == 'REF'
ref, base = B.rescore(ref0, maps), B.rescore(s0, maps)
alt = {k: {s: G.sam_alt(v[s]) for s in stems} for k, v in [('2', v2), ('3', v3)]}
arrays = {}


def assign(rows, gt, threshold, unique=True):
    # Original indices, stable confidence ordering, same-class, best unused GT.
    ids = np.full(len(rows), -1)
    used = set()
    for i in sorted((i for i, b in enumerate(rows) if U.valid_box(b)), key=lambda i: -rows[i].confidence)[:100]:
        b = rows[i]
        candidates = [(j, U.iou(b.xyxy, t.xyxy)) for j, t in enumerate(gt)
                      if b.category == t.category and (not unique or j not in used)]
        j, ov = max(candidates, key=lambda x: x[1], default=(-1, 0))
        if ov >= threshold:
            ids[i] = j
            used.add(j)
    return ids


def gather(s):
    size, rows = dims[s], base[s]
    a, b = alt['2'][s], alt['3'][s]
    p, m = C.to_pixel(rows, size), C.to_pixel(ref[s], size)
    ext = R.extent(p)
    both = np.isfinite(a).all(1) & np.isfinite(b).all(1)
    valid = np.array(list(map(U.valid_box, rows)), bool)
    joint = (valid & both)[:, None] & (abs(a-p) <= .1*ext) & (abs(b-p) <= .1*ext)
    t = C.to_pixel(S.geometry(rows, v3[s], size, maps[s], R, B), size)
    z = np.where(joint & (a != b), t, m)
    def legal(x):
        o = C.iou_pairs(m, x)
        return (o >= hg[1]) & (o < hg[2])
    hedge = valid & both & legal(a) & legal(b)
    gt = np.vstack([C.to_pixel(truth[s], size), np.full((1, 4), np.nan)])
    target = gt[assign(rows, truth[s], .5)]
    oracle = gt[assign(rows, truth[s], .5, False)]
    return dict(p=p, a=a, b=b, m=m, t=t, z=z, ext=ext, joint=joint, both=both, hedge=hedge,
                target=target, oracle=oracle, cls=np.array([r.category for r in rows], int),
                conf=np.array(maps[s]), size=R.size_band(p), width=np.full(len(p), size[0]),
                fold=np.full(len(p), fold[s]), shared=np.full(len(p), shared[s]))


data = {s: gather(s) for s in stems}
D = {k: np.concatenate([data[s][k] for s in stems]) for k in data[stems[0]]}
ends = np.cumsum([len(base[s]) for s in stems])[:-1]


def diagnostic():
    matched = np.isfinite(D['target'][:, 0])
    ok = matched & D['both']
    d = {k: a[ok] for k, a in D.items()}
    gt = d['target']
    u = {k: C.iou_pairs(d[k], gt) for k in ('p', 'a', 'b', 'm', 't', 'z')}
    def stats(idx):
        def pair(x, y):
            a, b, p = [u[k][idx] for k in (x, y, 'p')]
            def win(v):
                return [int(v.sum()), float(v.mean())]
            def diff(v):
                return np.mean(v[v > 1e-12]) if (v > 1e-12).any() else None
            i, j = a-p > 1e-12, b-p > 1e-12
            return dict(mean_iou=[p.mean(), a.mean(), b.mean()], improve2=win(i), improve3=win(j),
                        only2=win(i & ~j), only3=win(j & ~i), both=win(i & j), neither=win(~(i | j)),
                        win2=win(a-b > 1e-12), win3=win(b-a > 1e-12), margin2=diff(a-b), margin3=diff(b-a))
        return dict(n=int(idx.sum()), raw=pair('a', 'b'), native33=pair('m', 't'), common33=pair('m', 'z'))
    def edge(i, mask):
        a, b, p = [(C.outward(d[k], gt)/d['ext'])[:, i][mask] for k in ('a', 'b', 'p')]
        return dict(n=len(a), signed_mean=[p.mean(), a.mean(), b.mean()],
                    mae=[abs(p).mean(), abs(a).mean(), abs(b).mean()], rho=np.corrcoef(a, b)[0, 1],
                    rho_move=np.corrcoef(a-p, b-p)[0, 1], opposite=np.mean(a*b < 0),
                    win2=np.mean(abs(a)+1e-12 < abs(b)), win3=np.mean(abs(b)+1e-12 < abs(a)),
                    min_mae=np.minimum(abs(a), abs(b)).mean())
    groups = dict(cls=d['cls'], size=d['size'], width=d['width'], fold=d['fold']+1,
                  shared=d['shared'], prompt=np.searchsorted([.75, .9], u['p'], side='right'))
    allrows = np.ones(len(gt), bool)
    return dict(classes=U.CLASSES, rows=len(matched), gt=sum(map(len, truth.values())), matched=matched.sum(),
                all=stats(allrows), edges={k: dict(raw=edge(i, allrows), joint=edge(i, d['joint'][:, i]))
                                          for i, k in enumerate('LTRB')},
                groups={k: {str(x): stats(a == x) for x in np.unique(a)} for k, a in groups.items()})


def hits(pred, flags):
    result = {}
    for threshold in (.9, .95):
        sets = {}
        for name in ('REF', 'HS', 'HS3', 'HSD'):
            total, extra = set(), set()
            for s in stems:
                ids = assign(pred[name][s], truth[s], threshold)
                for i in np.flatnonzero(ids >= 0):
                    key = (s, ids[i])
                    total.add(key)
                    if name != 'REF' and flags[name][s][i]:
                        extra.add(key)
            sets[name] = total, extra
        orig = sets['REF'][0]
        def overlap(a, b):
            return dict(only2=len(a-b), only3=len(b-a), both=len(a & b))
        result[str(threshold)] = dict(hedge_tp=overlap(sets['HS'][1], sets['HS3'][1]),
            new_hedge_tp=overlap(sets['HS'][1]-orig, sets['HS3'][1]-orig),
            arms={k: dict(tp=len(t), hedge=len(h), new=len(t-orig), lost=len(orig-t)) for k, (t, h) in sets.items()})
    return result


def endpoints(channel):
    if channel == 'M':
        return D['m'], D['z']
    return D['a'], np.where(D['hedge'][:, None], D['b'], D['a'])


def legal_hedge(x):
    overlap = C.iou_pairs(x, D['m'])
    return (overlap >= hg[1]) & (overlap < hg[2]) & (x[:, 0] < x[:, 2]) & (x[:, 1] < x[:, 3])


def oracle(channel):
    a, b = endpoints(channel)
    best, score = a.copy(), C.iou_pairs(a, D['oracle'])
    for bits in sorted(product([False, True], repeat=4), key=lambda z: -sum(z)):
        x = np.where(bits, b, a)
        val = C.iou_pairs(x, D['oracle'])
        sel = val > score + 1e-12
        if channel == 'H':
            sel &= legal_hedge(x)
        best[sel], score[sel] = x[sel], val[sel]
        if all(bits):
            yield 'box', best.copy()
    yield 'edge', best


def render(x, channel, add_hs=False):
    pred = {}
    for s, xy in zip(stems, np.split(x, ends)):
        r, size = ref[s], dims[s]
        if channel == 'H':
            pred[s] = G.assemble(r, G.hedges(r, xy, size, *hg))[0]
        else:
            rows = [C.to_box(v, size, b) if np.any(v != u) else b for v, u, b in zip(xy, data[s]['m'], r)]
            pred[s] = G.assemble(rows, G.hedges(r, alt['2'][s], size, *hg))[0] if add_hs else rows
    return pred


def score(name, pred):
    met, table, _ = V.score_table(truth, dims, stems, pred, weights)
    if name in ('REF', 'T33', 'D33', 'HS', 'HS3', 'HSD'):
        old = history['sources'][pool]['arms'][name]['metrics']
        assert max(abs(met[k]-old[k]) for k in keys) < 1e-10, name
    def subset(ss):
        return E.metrics({s: truth[s] for s in ss}, {s: pred[s] for s in ss})[MAP]
    entry = dict(metrics={k: met[k] for k in keys}, per_class={k: v['AP50-95'] for k, v in met['per_class'].items()},
                 folds=[subset([s for s in stems if fold[s] == f]) for f in range(5)],
                 new=subset([s for s in stems if not shared[s]]), shared=subset([s for s in stems if shared[s]]))
    arrays[name] = table
    for k in ('REF', 'HS'):
        if name == k or k not in results['arms']:
            continue
        ctrl = results['arms'][k]
        pc = {c: 100*(v-ctrl['per_class'][c]) for c, v in entry['per_class'].items()}
        entry['vs_'+k] = dict(paired=V.paired(table, arrays[k]), per_class_pp=pc, drop2_pp=S.drop_top2(pc),
                              folds_pp=100*(np.array(entry['folds'])-ctrl['folds']),
                              new_pp=100*(entry['new']-ctrl['new']), shared_pp=100*(entry['shared']-ctrl['shared']))
    results['arms'][name] = entry
    print(name, met[MAP], flush=True)
    C.write_json(out.with_suffix('.json'), results)


def first():
    pred, flags, counts = {'REF': ref, 'S0': base}, {}, {}
    for name, src in [('HS', '2'), ('HS3', '3'), ('HSD', '23')]:
        pred[name], flags[name], counts[name] = G.build(ref, alt, src, dims, stems, *hg)
    results.update(diagnostic=diagnostic(), hits=hits(pred, flags), counts=counts)
    for k in ('REF', 'HS', 'S0', 'HS3', 'HSD'):
        score(k, pred[k])
    for k in ('T33', 'D33'):
        score(k, {s: S.geometry(s0[s], v3[s] if k == 'T33' else S.mean_evidence(v2[s], v3[s]),
                                dims[s], maps[s], R, B) for s in stems})
    for channel in ('M', 'H'):
        for kind, x in oracle(channel):
            score(channel+'_'+kind, render(x, channel))
    np.savez(out.with_suffix('.npz'), REF=arrays['REF'], HS=arrays['HS'])


results = dict(pool=pool, arms={}, scenes=len(set(scenes.values())), new_images=sum(not shared[s] for s in stems))
if stage == 'oracle':
    first()
elif stage == 'fit':
    from predict import second
    second(sys.modules[__name__])
else:
    raise ValueError(stage)
