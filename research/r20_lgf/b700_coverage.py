"""R20 post-admission diagnostic only. No fusion or fitting. Run from TX project root."""
import json
from collections import Counter, defaultdict
from single import annotation, candidates, read, SPLITS, SCENES, FA, DIR, sha, top_predictions, E
from e05_competition_eval import CLASSES
from assets import image_set

assert read(DIR/'R/admission.json')['passed']
names, gt, _ = annotation('B')
scene = read(SCENES)['scene_groups']
a, b = image_set(SPLITS['A']), set(names)
assert len(a) == len(b) == 700 and not a & b
assert not ({scene[s] for s in a} & {scene[s] for s in b})
assert sum(map(len, gt.values())) == 5296
files = {'DA': DIR/'D/B.json.gz', 'FA': FA['B']}
hashes = {k: sha(p) for k,p in files.items()}
assert hashes['DA'] == read(DIR/'D/B.json')['sha']
assert hashes['FA'] == read(DIR/'assets.json')['B']['raw_sha']
banks = {k: candidates(p, names) for k,p in files.items()}
top = {k:{s:top_predictions(rows) for s,rows in data.items()} for k,data in banks.items()}
coverage = {}
for mode,inputs in [('nms70', banks), ('nms70_top100', top)]:
    counts = defaultdict(Counter)
    for s in names:
        ds, fs = (E.quality(gt[s], inputs[k][s]) for k in ('DA', 'FA'))
        for g,d,f in zip(gt[s], ds, fs, strict=True):
            for key in ('all', CLASSES[g.category]):
                cnt = counts[key]
                cnt['GT'] += 1
                for t in (.75, .90, .95):
                    which = 'both' if min(d,f)>=t else 'DA_only' if d>=t else 'FA_only' if f>=t else 'neither'
                    cnt[f'{t:.2f}_{which}'] += 1
                    if which.endswith('_only'):
                        if abs(d-f)>.02: cnt[f'{t:.2f}_{which}_gap_gt_0.02'] += 1
                        if min(d,f)>=.5: cnt[f'{t:.2f}_{which}_other_ge_0.50'] += 1
                cnt['margin_0.02_'+('DA' if d-f>.02 else 'FA' if f-d>.02 else 'neither')] += 1
    coverage[mode] = counts
scores = {'FA': E.metrics(gt,top['FA']), 'DA':read(DIR/'D/single.json')['B_fold']['metrics']}
print(json.dumps({'B_images':len(names), 'B_scenes':len({scene[s] for s in names}), 'B_GT':5296,
  'asset_sha256':hashes, 'nms70_rows':{k:sum(map(len,d.values())) for k,d in banks.items()},
  'B_AP':{k:{m:r[m] for m in ('mAP50-95','AP50','AP75','AP90','AP95')} for k,r in scores.items()},
  'coverage':coverage},indent=2))
