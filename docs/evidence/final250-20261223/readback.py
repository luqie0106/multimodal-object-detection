"""TX only. Read archived H600 predictions, print aggregates. No fusion or model calls."""
import collections, gzip, hashlib, json, sys
from pathlib import Path
import numpy as np

R = Path.home() / 'projects/mmd'
X = R / 'runs/research'
V = Path.home() / '.local/share/mmd-q-ssd-20261221'
E = X / 'dot62-exact250-h600-20261221a'
N = V / 'cli-night-1222'
Z = V / 'dot-null-slot-20261222/private'
M = X / 'astra-mask-vanilla-extend-prep-20261221a/E5/score'
sys.path.insert(0, str(R))
from e05_competition_eval import Box, CLASSES, IOU_THRESHOLDS, top_predictions, iou, score_competition

def read(f, sha=None):
    b = f.read_bytes()
    if sha:
        assert hashlib.sha256(b).hexdigest() == sha, f
    return json.loads(gzip.decompress(b) if f.suffix == '.gz' else b)

ledger = read(X/'dot62-blank-search-20261221/mature-ledger.json',
              'e2a874cf29fcca6dacbf60ea5ababa9890f15ead22a408250c5a077abee897a6')
nov = set(read(R/'runs/val/mmd-r4-claude-diagnostics/scene_lists.json',
               '130c5025503c85d13d6a2634d968052f67df1267370f0b7bd4301837ec4a5964')['novel'])
ims = collections.defaultdict(list)
gt = collections.defaultdict(list)
for i, r in enumerate(ledger):
    s = r['s']
    assert r['i'] == len(ims[s])
    ims[s].append(i)
    gt[s].append(Box(CLASSES.index(r['c']), tuple(r['bbox'])))
assert len(ims) == 600 and len(ledger) == 4028 and len(nov) == 145
new = np.array([r['s'] in nov for r in ledger])
scene = np.array([r['sc'] for r in ledger])
cls = np.array([r['c'] for r in ledger])
assert new.sum() == 925
th = np.array(IOU_THRESHOLDS)

def decode(d, keys):
    return {s: [Box(int(q[0]), tuple(q[1:5]), q[5]) for q in d[s]] for s in keys}

def match(d):
    # E05 within each image. Cross-image ranking cannot change a local assignment.
    w = np.zeros((len(ledger), 10), bool)
    for s, preds in d.items():
        for b in top_predictions(preds):
            taken = set()
            target = [(iou(b.xyxy, t.xyxy), j) for t, j in zip(gt[s], ims[s]) if b.category == t.category]
            for val, j in sorted(target, key=lambda a: -a[0]):
                if val < .5:
                    break
                free = (val >= th) & ~w[j]
                if free.any():
                    for k in np.flatnonzero(free):
                        if k not in taken:
                            w[j, k] = True
                            taken.add(k)
    return w

def pct(d, keys):
    return score_competition({s: gt[s] for s in keys}, d)

ref = decode(read(E/'final-REF.json.gz',read(E/'final-seal.json')['hashes']['REF']), ims)
ref_map = 100*pct(ref, ims)['mAP50-95']
assert abs(ref_map-69.75245) < .00001, ref_map
wr = match(ref)
arms = {'C': N/'n2/formal/C', 'T': N/'n3-reppoints/formal/T', 'O': N/'n3-reppoints/formal/O'}
native, receipts = {}, {}
for a, d in arms.items():
    done = read(d/'score/complete.json')
    manifest = read(d/'export/export-complete.json', done['export_sha256'])
    hits = np.zeros_like(wr)
    rows = 0
    for s, ids in ims.items():
        q = read(d/'export'/f'{s}.json.gz',manifest['shard_sha256'][s])
        assert q['stem'] == s
        w,h = q['size']
        rows += len(q['rows'])
        for t, j in zip(gt[s],ids):
            best = max((iou(t.xyxy,(l/w,u/h,r/w,b/h)) for c,_,l,u,r,b in q['rows'] if c==t.category),default=0.)
            hits[j] = best >= th
    native[a] = hits
    receipts[a] = dict(rows=rows, checkpoint=manifest['checkpoint_sha256'], export=done['export_sha256'],
                       scores=done['score_assets'], seconds=done['resources'])

def count(m):
    return [int(m.sum()), len(set(scene[m])), int(new[m].sum())]

def by_class(m):
    return dict(collections.Counter(cls[m]))

def vector(x):
    return np.round(x,6).tolist()

result = dict(REF_pct=ref_map, rows_145=int(new.sum()), scenes_145=len(set(scene[new])),
              receipts=receipts, pools={})
shared = {}
for p in ('P2E2','P13E2'):
    paths = {'A': M/f'{p}-A.npz', 'Z': Z/f'{p}-null-scores.npz', 'F': M/f'{p}-vanilla.npz',
             'RP': V/f'dot-rp9-lineage-1222/score/{p}-RP.npz',
             'FL': V/f'dot-florence-native-1222/score/{p}-T.npz',
             'OM': V/f'omdet-native-20261222a/source/score/{p}-omdet.npz',
             'OWL': X/f'dot62-owl-reopen-modern-20261222a/score/{p}-owl.npz',
             **{a: V/f'astra-field-1222/out/partsH/pool/{p}-{a}.npz' for a in 'KJD'},
             **{a: d/f'score/{p}-scores.npz' for a,d in arms.items()}}
    paths.update({a: N/f'n3-reppoints/formal/{q}/score/{p}-scores.npz' for a,q in [('NC','C'),('S','S')]})
    wins, ap, pc = {}, {}, {}
    for a, f in paths.items():
        with np.load(f,allow_pickle=False) as z:
            assert z['stems'].tolist()==list(ims), a
            if a in arms:
                assert hashlib.sha256(f.read_bytes()).hexdigest()==receipts[a]['scores'][f.name]
            wins[a], ap[a], pc[a] = z['winners']>=0, z['ap'], z['per_class']
    assert np.array_equal(wins['A'],np.array([r[p]['wins'] for r in ledger]))
    missing = np.array([r[p]['any'] for r in ledger])[:,None] < th
    no_cls = np.array([r[p]['same'] for r in ledger])[:,None] < th
    gains = {a:w & ~wins['Z'] for a,w in wins.items()}
    losses = {a:~w & wins['Z'] for a,w in wins.items()}
    out = result['pools'][p] = dict(arms={}, pairs={}, evidence={})
    novel = [s for s in ims if s in nov]
    null = {}
    for i in range(0,600,20):
        null.update(read(Z/f'{p}-{i:03}.json.gz')['batch'])
    sub = {}
    for a in ['Z',*arms]:
        d = null if a=='Z' else read(arms[a]/f'score/{p}-noGT.json.gz')
        pr = decode(d,novel)
        sc = pct(pr,novel)
        assert abs(sc['mAP50-95']*100-ap[a][606,0])<1e-6, (a,sc['mAP50-95'],ap[a][606,0])
        sub[a] = np.array([sc['per_class'][c]['AP50-95'] for c in CLASSES])*100
    for a in paths:
        delta = ap[a]-ap['Z']
        row = out['arms'][a] = dict(map=round(float(ap[a][0,0]),6),vsZ=vector(delta[[0,606],0]),
                                   class_vsZ=vector((pc[a]-pc['Z']).mean(1)),
                                   iou_vsZ=vector((pc[a]-pc['Z']).mean(0)),
                                   gain=vector(gains[a].sum(0)), loss=vector(losses[a].sum(0)),
                                   gain_REF_misses=vector((gains[a]&~wr).sum(0)))
        if a not in arms:
            continue
        # A change with the exact same set of matched GTs can only change AP via the ranked TP/FP sequence.
        stable = np.stack([~(wins[a]^wins['Z'])[cls==c].any(0) for c in CLASSES])
        diff = pc[a]-pc['Z']
        row['identical_TP_cells'] = int(stable.sum())
        row['rank_only_pp'] = round(float(diff[stable].sum()/120),6)
        row['uav145_loss'] = vector(losses[a][new & (cls=='uav')].sum(0))
        row['class145_vsZ']=vector(sub[a]-sub['Z'])
        row['CI95_vsZ']=read(arms[a]/'score/complete.json')['results'][p]['empty_slot']['paired_scene_ci95_pp']
        strict = native[a] & missing & gains[a]
        row['strict']=vector(strict.sum(0))
        row['strict_REF_misses']=vector((strict&~wr).sum(0))
        row['wrong_only']=vector((native[a]&~missing&no_cls&gains[a]).sum(0))
        row['gain145']=vector(gains[a][new].sum(0))
        row['loss145']=vector(losses[a][new].sum(0))
    shared[p] = {a:gains[a] & ~wr for a in ['C','T','O','F','K','FL','OM','OWL']}
    for a,b in [('C','T'),('C','O'),('T','O'),('C','F'),('C','K'),('K','J'),('T','RP'),('T','K'),
                ('T','FL'),('T','OM'),('T','OWL'),('C','FL'),('C','OM')]:
        k=a+'-'+b
        stats=out['pairs'][k]={}
        for j,t in enumerate(th):
            x,y = gains[a][:,j],gains[b][:,j]
            l,r = losses[a][:,j],losses[b][:,j]
            stats[f'{t:.2f}']=[count(m) for m in (x&~y,x&y,y&~x,l&~r,l&r,r&~l,x&~y&~wr[:,j],x&y&~wr[:,j],y&~x&~wr[:,j])]
            if k=='C-T':
                stats[f'{t:.2f}'] += [len(set(scene[x])&set(scene[y])),len(set(scene[l])&set(scene[r])),
                    len(set(scene[x])&set(scene[r])),len(set(scene[y])&set(scene[l]))]
        if k in ('T-O','C-T','C-F'):
            stats['second_gain_classes']=[by_class(gains[b][:,j]&~gains[a][:,j]) for j in (5,7)]
            stats['gain_classes']=[by_class(gains[a][:,j]&~gains[b][:,j]) for j in (5,7)]
            stats['loss_classes']=[by_class(losses[a][:,j]&~losses[b][:,j]) for j in (5,7)]
    for ph,a,b in [('a','O','NC'),('b','T','S')]:
        ev = read(N/f'n3-reppoints/analysis/n3{ph}-events.private.json.gz')
        for t,j in [('0.75',5),('0.85',7)]:
            ids = [e['gt_index'] for e in ev if e['pool']==p and e['iou']==t and e['evidence']=='known_true_extra_winner']
            m=np.isin(np.arange(len(ledger)),ids)
            assert (wins[a][m,j]&~wins[b][m,j]).all()
            out['evidence'][a+t] = dict(all=count(m),classes=by_class(m),also_vsZ=count(m&gains[a][:,j]),
               also_vsZ_REFmiss=count(m&gains[a][:,j]&~wr[:,j]),also_C=count(m&gains['C'][:,j]),
               also_vsZ_missing=count(m&gains[a][:,j]&missing[:,j]))
both = {a:r & shared['P13E2'][a] for a,r in shared['P2E2'].items()}
both.update(C_only=both['C']&~both['T'], T_only=both['T']&~both['C'], CT=both['C']&both['T'])
result['REF_missed_both_gained'] = {
    a:dict(bands=vector(r.sum(0)),unique=count(r.any(1)),classes=by_class(r.any(1)))
    for a,r in both.items()}
print(json.dumps(result,ensure_ascii=False, separators=(',', ':')))
