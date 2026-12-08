"""One CPU-only V12 novelty/budget diagnostic using existing candidate caches."""
import run as S
import time
import resource
from pathlib import Path
import numpy as np
from e05_competition_eval import CLASSES, valid_box
from postproc_eval import CUTOFF

start = time.monotonic()
assert (S.OUT/'migrate_execution.json').exists(), 'Finish and verify V12 migration first'
d = S.cached()
stems, gt = d['stems'], d['gt']
thresholds = np.array([.5, .75, .9, .95])
local_quality = []
root = Path('runs/research/r29-readonly')
for stem in stems:
    rec = S.R.read(root/'inference'/f'{stem}.json.gz')
    local = sum((S.R.unpack({'s':rec['views'][str(i)]['accepted']})['s'] for i in range(4)), [])
    local_quality.extend(S.best_quality(local, gt[stem])[0])
strong = np.maximum(d['rawq']['strong_raw_union'], local_quality)
prior = S.R.read(root/'objects.json.gz')
prior = {(r['stem'],r['j']):r['q_union'] for r in prior}
broader = np.maximum(strong, [prior[(s,j)] for s in stems for j in range(len(gt[s]))])
category = np.array([b.category for s in stems for b in gt[s]])
def counts(q):
    return [int((np.asarray(q)>=t).sum()) for t in thresholds]
sources = {}
for name in ['R6','R7best','R7final']:
    q = d['rawq'][name]
    sources[name] = dict(coverage=counts(q),
        unique_vs_v12_plus_rfbest=[int(((q>=t)&(strong<t)).sum()) for t in thresholds],
        unique_vs_broader_plus_local=[int(((q>=t)&(broader<t)).sum()) for t in thresholds],
        per_class_unique_vs_broader={c:[int(((q>=t)&(broader<t)&(category==j)).sum()) for t in thresholds]
            for j,c in enumerate(CLASSES)})
budgets = {}
for name in ['V12','V12-Final','V12-Both','V12-Cross']:
    bank = S.R.unpack(S.R.read(S.OUT/'banks'/f'{name}.json.gz'))
    top = S.pred(name)
    eligible = {s:[b for b in bank[s] if b.confidence>CUTOFF and valid_box(b)] for s in stems}
    qbank = counts(np.concatenate([S.best_quality(bank[s],gt[s])[0] for s in stems]))
    qeligible = counts(np.concatenate([S.best_quality(eligible[s],gt[s])[0] for s in stems]))
    qtop = counts(np.concatenate([S.best_quality(top[s],gt[s])[0] for s in stems]))
    budgets[name] = dict(bank=qbank,eligible=qeligible,top100=qtop,
        cutoff_loss=(np.array(qbank)-qeligible).tolist(),
        truncation_loss=(np.array(qeligible)-qtop).tolist())
S.save('migration_coverage.json',dict(thresholds=thresholds,
    scope='Nonexclusive per-GT same-class maximum IoU, not AP/one-to-one matches. V12 raw plus existing alternate RF Best; broader also includes archived R15/R22 sources. Original raw full W retained even where V12 NMS suppresses it, conservative novelty reference.',
    strong_raw_plus_local=counts(strong),broader_raw_plus_local=counts(broader),sources=sources,budgets=budgets,
    seconds=time.monotonic()-start,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    source_sha256=S.R.sha(__file__),exit_code=0))
print('V12 novelty and cutoff/top100 diagnosis complete; no fusion or AP rerun',flush=True)
