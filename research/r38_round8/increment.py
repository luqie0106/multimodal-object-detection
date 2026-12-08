"""C3-only increment to the sealed Round8 geometry census. Windows CPU only."""
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
if os.name != 'nt':
    raise RuntimeError('Execute numerical work on Windows CPU')
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

import argparse
import gzip
import json
import time
import numpy as np
import psutil
import r15_score as P
import r38_r39_evaluate as E
from e05_competition_eval import Box
from r9_cpu.d2_rt_duplicates_lib import nms
from research.round8.box_api import quality
from research.round8.box_metrics import localization, _pearson, _summary, RESIDUAL_NAMES
from threadpoolctl import threadpool_info, threadpool_limits

R38 = Path('runs/ops/r38-c3')
OLD = Path('runs/research/mmd-round8-box/lineage-02/evidence')
STUDY = Path('runs/research/mmd-round8/fixed-03/evidence')
TS = (.5, .75, .9, .95)


def gate():
    complete = P.read(R38 / 'pipeline-complete.json')
    attempt = R38 / 'attempts' / complete['attempt']
    assert int((attempt / 'exit_code.txt').read_text()) == 0
    for stage in ('epoch1', 'epoch2', 'fit', 'export', 'score'):
        assert int((attempt / stage / 'exit_code.txt').read_text()) == 0
        proc = P.read(attempt / stage / 'process.json')
        assert proc['CleanupOk'] and proc['ActiveProcessesAfterCleanup'] == 0
    score = R38 / 'evaluations' / complete['attempt'] / 'report.json'
    assert P.sha(score) == complete['score_report_sha256']
    assert P.sha(R38 / 'endpoint/report.json') == complete['export_report_sha256']
    train = P.read(R38 / 'train/complete.json')
    for name, digest in train['identity']['sources'].items():
        assert P.sha(name) == digest, ('R38 source identity changed', name)
    assert train['epochs'] == 100 and train['boundaries'] == 8800
    assert train['selected'] == 'final100-ema.pth'
    assert P.sha(R38 / 'train/final100-ema.pth') == train['ema_sha256']
    epochs = [P.read(R38 / f'train/epoch-{i:03}.json') for i in range(1, 101)]
    assert P.sha(R38 / 'train/last.pth') == train['full_state_sha256']
    for i, row in enumerate(epochs, 1):
        assert row['epoch'] == i and row['last_iter'] == i*700-1
        assert (row['samples'], row['crop_samples'], row['native_samples'], row['boundaries']) == (1400,350,1050,88)
        assert all(np.isfinite(v) for v in row['train'].values())
    assert epochs[-1]['counters'] == train['counters']
    return dict(pipeline=complete, train=train, score=P.read(score), score_path=str(score),
                epochs=epochs, checkpoint_bytes_verified=True)


def assets():
    receipt = P.read('docs/evidence/round8/box/final_receipt.json')
    verified = {}
    for r in receipt['artifacts']:
        p = OLD / Path(r['path']).name
        assert p.stat().st_size == r['bytes'] and P.sha(p) == r['sha256'], p
        verified[str(p)] = r['sha256']
    with gzip.open(OLD / 'objects.jsonl.gz', 'rt', encoding='utf-8') as f:
        objects = [json.loads(line) for line in f]
    assert len(objects) == 4028
    spec = P.read('mmd_r38_r39_v16.json')
    stems = [p.stem for p in E.validation_images(E.checked(Path('.'), spec['manifest']), Path('.'))]
    truth, dims = E.truth_inputs(Path('.'), spec, stems)
    # Retain empty-GT images in the scoring population and original manifest order.
    assert [(s,j) for s in stems for j in range(len(truth[s]))] == [(r['stem'],r['j']) for r in objects]
    for r in objects:
        gt = truth[r['stem']][r['j']]
        assert [gt.category,*gt.xywh] == r['gt']
    with np.load(OLD / 'aligned_gt.npz', allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    assert list(arrays['stems']) == [r['stem'] for r in objects]
    assert list(arrays['gt_index']) == [r['j'] for r in objects]
    return objects, truth, dims, arrays, verified


def resource():
    assert 'torch' not in sys.modules
    p = psutil.Process()
    return dict(priority=str(p.nice()), peak_wset=p.memory_info().peak_wset,
                threads=threadpool_info(), torch_imported=False,
                available_memory=psutil.virtual_memory().available)


def main(out):
    start = time.monotonic()
    out.mkdir(parents=True, exist_ok=False)
    run = gate()
    objects, truth, dims, old, verified = assets()
    meta, c3, admission = E.export(R38 / 'endpoint', list(truth))
    assert meta['checkpoint_sha256'] == run['train']['ema_sha256']
    assert meta['complete_sha256'] == P.sha(R38 / 'train/complete.json')
    assert meta['identity'] == run['train']['identity']
    loc, arr = localization(truth, {'C3': c3}, dims)
    q = dict(old)
    q['q__C3'] = arr['iou']['C3']
    q['residual__C3'] = arr['residual']['C3']
    q['residual_pixels__C3'] = arr['residual_pixels']['C3']
    q['q__C3_nms'] = np.concatenate([quality(truth[s], nms(c3[s], .7)) for s in truth])
    pairs = {}
    for p in ('X', 'Full', 'Best', 'Final', 'R7'):
        common = (q['q__C3'] >= .5) & (q['q__'+p] >= .5)
        a, b = q['residual__C3'][common], q['residual__'+p][common]
        norm = np.linalg.norm(a[:, :2], axis=1)*np.linalg.norm(b[:, :2], axis=1)
        valid = norm > 0
        pairs[p] = dict(common_gt=int(common.sum()), iou_r=_pearson(q['q__C3'], q['q__'+p]),
            residual_r={name: _pearson(a[:, i], b[:, i]) for i, name in enumerate(RESIDUAL_NAMES[:4])},
            center_cosine=_summary((a[valid, :2]*b[valid, :2]).sum(1)/norm[valid]),
            common_absolute_residual=dict(C3=np.mean(abs(a), axis=0).tolist(), other=np.mean(abs(b), axis=0).tolist()))
    overlap = {}
    for base in ('V16', 'V20'):
        overlap[base] = {}
        for stage, suffix in (('raw', ''), ('nms', '_nms')):
            overlap[base][stage] = {}
            for t in TS:
                missing = q['q__'+base+'_input'] < t
                codes = sum((q['q__'+p+suffix] >= t).astype(int)*(1 << i) for i, p in enumerate(('C3','Best','Final')))
                overlap[base][stage][str(t)] = {str(code): int((missing & (codes == code)).sum()) for code in range(8)}
    slices = {}
    for field in ('size', 'scene_slice'):
        slices[field] = {}
        for val in sorted({r[field] for r in objects}):
            mask = np.array([r[field] == val for r in objects])
            slices[field][val] = dict(gt=int(mask.sum()), coverage={p:{str(t):int((mask & (q['q__'+p] >= t)).sum()) for t in TS} for p in ('C3','X','Full','Best','Final')},
                c3_new={base:{str(t):int((mask & (q['q__C3']>=t) & (q['q__'+base+'_input']<t)).sum()) for t in TS} for base in ('V16','V20')})
    np.savez_compressed(out/'aligned_gt.npz', **q)
    P.write(out/'admission.json', dict(run=run, export=meta, validation=admission, verified_old_assets=verified,
        resource=resource(), source_sha256=P.sha(__file__)))
    P.write(out/'report.json', dict(localization=loc, c3_pairs=pairs, overlap=overlap, slices=slices,
        bit_order=['C3','Best','Final'], baseline_scores_reused=True, old_geometry_recomputed=False,
        resource=resource(), seconds=time.monotonic()-start, exit_code=0,
        artifacts={p.name:dict(sha256=P.sha(p),bytes=p.stat().st_size) for p in out.iterdir()}))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', required=True, type=Path)
    a = ap.parse_args()
    with threadpool_limits(limits=2):
        main(a.output)
