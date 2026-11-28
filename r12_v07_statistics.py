"""CPU-only paired scene statistics for the frozen RT1024/1280 weight-2/2 case."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from PIL import Image
from e05_competition_eval import read_labels, score_competition, validation_images, CLASSES
from r4b_evaluate import rank_diagnostics, scene_resamples
from r9_validate_cpu import weighted_metrics, rows_file
from r7_11m_complement import load_rows
from r4b_collect_candidates import digest, HOLDOUT_HASH
from r11_deim import write_json

BASE='frozen_f1_rt1024_w4'
SELECTED='rt1024_2_highres1280_2'
METRICS=('mAP50-95','AP50','AP75','AP90','AP95')


def run(a):
    if a.output.exists():raise FileExistsError(a.output)
    manifest=json.loads((a.source/'score.json').read_bytes())
    if manifest['protocol']!='mmd-r11-rt-views-h600-v1' or manifest['fusion']!={'rt_nms_iou':.70,'rt_total_weight':4,'wbf_iou':.75,'top':100}:
        raise ValueError('Frozen RT TTA protocol/policy differs')
    if not manifest['baseline_parity']['passed'] or digest(a.val_list)!=HOLDOUT_HASH:
        raise ValueError('Frozen H600 baseline/manifest differs')
    images=validation_images(a.val_list,a.dataset);stems=[p.stem for p in images]
    if manifest['original_rt1024_report']['image_stems']!=stems:raise ValueError('H600 image IDs differ')
    truth=rows_file(a.truth_cache)['truth']
    dimensions=json.loads(a.dimensions.read_bytes())
    if set(truth)!=set(stems) or set(dimensions)!=set(stems):raise ValueError('Cached truth/dimension IDs differ from frozen H600')
    truth={s:truth[s] for s in stems}
    scenes=json.loads(a.scenes.read_bytes())['scene_groups'];groups=defaultdict(list)
    for i,s in enumerate(stems):groups[scenes[s]].append(i)
    draws=scene_resamples(list(groups.values()),len(stems),a.repeats)
    largest=sorted(groups,key=lambda s:(-len(groups[s]),str(s)))[:8]
    omissions=[]
    for scene in largest:
        weights=np.ones(len(stems),dtype=int);weights[groups[scene]]=0;omissions.append(weights)
    samples=[np.ones(len(stems),dtype=int),*draws,*omissions]
    tables={};point={};hashes={}
    for name in (BASE,SELECTED):
        path=a.source/'predictions'/f'{name}.json.gz'
        hashes[name]=digest(path)
        if hashes[name]!=manifest['prediction_sha256'][path.name]:raise ValueError('Frozen saved predictions changed: '+name)
        rows=load_rows(path,stems);rows={s:rows[s] for s in stems}
        rank,counts,_=rank_diagnostics(truth,rows,dimensions)
        tables[name]=weighted_metrics(rank,counts,samples)
        point[name]=score_competition(truth,rows)
        direct=point[name];expected=[direct['mAP50-95'],direct['mAP50'],direct['AP75'],direct['by_iou']['0.90'],direct['by_iou']['0.95']]
        if np.max(np.abs(tables[name][0]-expected))>1e-12:raise ValueError('Bootstrap scorer differs from direct official scorer')
        if abs(direct['mAP50-95']-manifest['cases'][name]['AP50-95'])>1e-12:raise ValueError('Saved score does not reproduce original result')
    delta=100*(tables[SELECTED]-tables[BASE])
    output={'protocol':'mmd-r12-v07-targeted-scene-statistics-v1','baseline':BASE,'selected':SELECTED,
        'images':len(stems),'scene_groups':len(groups),'repeats':a.repeats,'seed':20261124,
        'point_delta_pp':dict(zip(METRICS,map(float,delta[0]))),
        'paired_scene_bootstrap':{m:{'ci95_pp':np.quantile(delta[1:1+a.repeats,j],[.025,.975]).tolist(),
            'positive_fraction':float((delta[1:1+a.repeats,j]>0).mean())} for j,m in enumerate(METRICS)},
        'largest_scene_omission_delta_pp':{str(scene):dict(zip(METRICS,map(float,delta[1+a.repeats+i]))) for i,scene in enumerate(largest)},
        'per_class_delta_pp':{c:100*(point[SELECTED]['per_class'][c]['AP50-95']-point[BASE]['per_class'][c]['AP50-95']) for c in CLASSES},
        'truth_sha256':digest(a.truth_cache),'dimensions_sha256':digest(a.dimensions),'prediction_sha256':hashes,'score_sha256':digest(a.source/'score.json'),'scene_sha256':digest(a.scenes),
        'scope':'Post-screening paired scene uncertainty on historical H600. No multiple-selection correction, training-seed uncertainty or claim about Test1000. No weight search; Test1000 not read.'}
    write_json(a.output,output);print(json.dumps(output['paired_scene_bootstrap'],indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--dataset',type=Path,default=Path('datasets/Train2000'));p.add_argument('--val-list',type=Path,default=Path('.e02-split/multimodal_val_30.txt'))
    p.add_argument('--truth-cache',type=Path,default=Path('runs/val/mmd-r9b/joint-v1/truth.json.gz'));p.add_argument('--dimensions',type=Path,default=Path('runs/val/mmd-r9b/joint-v1/dimensions.json'))
    p.add_argument('--scenes',type=Path,default=Path('runs/val/mmd-r4a-scene-reviewed.json'));p.add_argument('--repeats',type=int,default=200)
    a=p.parse_args()
    if a.repeats<1:p.error('--repeats must be positive')
    run(a)
