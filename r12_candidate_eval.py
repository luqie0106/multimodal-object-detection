"""R12 CPU-only reuse of frozen R11 evaluator plus predeclared DEIM/RF fusion."""
import argparse
import gzip
import json
from pathlib import Path

import r11_candidate_eval as base
from e05_competition_eval import CLASSES, read_labels
from r4b_collect_candidates import digest
from r11_deim import write_json

# Extend the existing family registry within this process; no historical evaluator files change.
base.FAMILY_WEIGHT['rf'] = 1.0


def joint(deim_dir, rf_dir, output, stop_file=None):
    if output.exists(): raise FileExistsError(output)
    stems, channels, weights, members = base.f1_holdout(base.DEFAULT_DATASET, base.DEFAULT_VAL)
    banks = {}; provenance = {}
    for family, folder in (('deim', deim_dir), ('rf', rf_dir)):
        cache, _, report = base._validate_candidate_dir(folder, stems, family)
        banks[family] = base._read_rows(cache, stems); provenance[family] = report
    if digest(base.RT_CACHE) != base.RT_SHA256: raise ValueError('RT1400 cache identity differs')
    rt = {stem: base.class_aware_nms(rows, .70) for stem, rows in base._read_rows(base.RT_CACHE, stems).items()}
    truth = {stem: read_labels(base.DEFAULT_DATASET/'labels'/f'{stem}.txt')[0] for stem in stems}
    fuse, submit = base._fusion_backend()
    cases = {name:{} for name in ('F1', 'F1+RT4', 'DEIM+RF', 'F1+RT4+DEIM+RF-budget11')}
    for stem in stems:
        if stop_file and stop_file.exists(): raise SystemExit(75)
        y = [members[c][stem] for c in channels]
        cases['F1'][stem] = submit(fuse(y, weights, .75))
        cases['F1+RT4'][stem] = submit(fuse([*y,rt[stem]],[*weights,4],.75))
        cases['DEIM+RF'][stem] = submit(fuse([banks['deim'][stem],banks['rf'][stem]],[1,1],.75))
        cases['F1+RT4+DEIM+RF-budget11'][stem] = submit(fuse(
            [*y,banks['deim'][stem],banks['rf'][stem],rt[stem]], [*[float(w)*9/11 for w in weights],1,1,4], .75))
    metrics = {k:base._score_summary(truth,v) for k,v in cases.items()}
    if abs(metrics['F1']['mAP50-95']-base.F1_MAP_EXPECTED)>1e-7 or abs(metrics['F1+RT4']['mAP50-95']-base.ENHANCED_MAP_EXPECTED)>1e-7:
        raise ValueError('Joint evaluation failed frozen baseline parity')
    hits = base._unique_gt_hits(truth, banks['deim'], banks['rf'], thresholds=(.5,.75,.9,.95))
    for row in hits.values():
        for band in [row['total'], *row['by_normalized_gt_area'].values()]:
            band['common_misses'] = band['ground_truth']-band['reference_hits']-band['unique_hits']
    from r11_rt_views import _hit_correlation
    result = {'protocol':'mmd-r12-joint-v1', 'metrics':metrics,
        'provenance':provenance, 'RF_unique_hits_vs_DEIM':hits,
        'error_correlation':_hit_correlation(truth,banks['deim'],banks['rf']),
        'scope':'RF/DEIM Train1400-exclusive H600; historical F1 selection bias; Train2000 models ineligible',
        'small_object_definition':'normalized GT area <.001; hit recall diagnostics, not COCO AP-small',
        'fusion':'F1 weights *9/11; DEIM1 RF1 RT4; WBF .75; final confidence >.001 and top100',
        'Test1000':'not read'}
    output.mkdir(parents=True)
    wire = {case:{stem:[[b.category,*map(float,b.xywh),float(b.confidence)] for b in boxes]
                  for stem,boxes in predictions.items()} for case,predictions in cases.items()}
    cache=output/'predictions.json.gz';cache.write_bytes(gzip.compress(json.dumps(wire,allow_nan=False).encode(),mtime=0))
    result['predictions_sha256']=digest(cache)
    write_json(output/'comparison.json', result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--joint',action='store_true')
    p.add_argument('--candidate-dir',type=Path)
    p.add_argument('--candidate-family',choices=('rf','deim'),default='rf')
    p.add_argument('--deim-dir',type=Path);p.add_argument('--rf-dir',type=Path)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--stop-file',type=Path)
    a=p.parse_args()
    if a.joint:
        if a.deim_dir is None or a.rf_dir is None:p.error('--joint requires --deim-dir and --rf-dir')
        result=joint(a.deim_dir,a.rf_dir,a.output,a.stop_file)
    else:
        if a.candidate_dir is None:p.error('--candidate-dir required')
        result=base.evaluate(a.candidate_dir,a.output,candidate_family=a.candidate_family,stop_file=a.stop_file)
    print(json.dumps({'output':str(a.output/'comparison.json'),'cases':list(result['metrics'])}))


if __name__=='__main__':main()
