"""V06 metadata audit and frozen H600 transfer replay. CPU only; no Test predictions.

The cache map is {production_channel: {cache: path, report: path}} for the eight
full-model views. Reuse five unchanged historical banks, never fused top100.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from r13_deim_research import load, metrics, save, cache, OUT, JOB
from r9_cpu.base import sha, read_rows
from r9_cpu.d2_rt_duplicates_lib import nms
from postproc_eval import fuse, submit

PRODUCTION=Path('runs/val/mmd-r10-rtdetr-full-jobs/job-20261127-082551/F3-RTfull/submission_manifest.json')
F3=Path('runs/val/mmd-r8-f3/job-20261127-011345/F3/submission_manifest.json')
FULL={'r0_1024':'r0_full','b2long_1024':'b2long_full','b2long_1280':'b2long_full',
      'r1_1280':'r1_full','r1_1280_flip':'r1_full','r1_1536':'r1_full','r1_tiles_2x2':'r1_full'}


def production():
    prod=json.loads(PRODUCTION.read_bytes());f3=json.loads(F3.read_bytes())
    assert sha(F3)==prod['f3_manifest_sha256']
    assert prod['policy']=={'rt_nms_iou':.7,'rt_weight':4,'wbf_iou':.75,'conf_type':'avg','allows_overflow':False,'top':100}
    expected={**f3['checkpoints'],'r1_full':f3['r1_checkpoint_sha256'],
              'RTfull':prod['rt_checkpoint']['checkpoint_sha256']}
    return prod,expected


def audit(output):
    prod,expected=production();inventory=[]
    # Inspect metadata only. Test1000 candidate bytes are never loaded.
    for p in Path('runs').rglob('*.json'):
        if 'mmd-r13' in str(p):continue
        try:r=json.loads(p.read_bytes())
        except (ValueError,UnicodeError):continue
        if isinstance(r,dict) and r.get('checkpoint_sha256') in expected.values():
            inventory.append({'report':str(p),'checkpoint_sha256':r['checkpoint_sha256'],
                'scope':r.get('scope'),'images':r.get('images',r.get('image_count')),
                'channel':r.get('channel'),'candidate_sha256':r.get('candidate_sha256')})
    views=[]
    for row in prod['members']:
        c=row['channel'];family=FULL.get(c)
        views.append({**row,'family':family or 'historical-reuse',
            'checkpoint_sha256':expected[family] if family else None,
            'needs_export':family is not None,'forward_passes':600*(4 if row['grid']==2 else 1) if family else 0})
    views.append({'channel':'RTfull','family':'RTfull','checkpoint_sha256':expected['RTfull'],
        'imgsz':1024,'flip':False,'grid':0,'needs_export':True,'forward_passes':600})
    found=[r for r in inventory if r['images']==600 and r['candidate_sha256'] and r['scope']!='test']
    result={'protocol':'mmd-r13-v06-transfer-plan-v1','production_manifest':str(PRODUCTION),
        'production_manifest_sha256':sha(PRODUCTION),'F3_manifest_sha256':sha(F3),
        'checkpoint_identity':expected,'production_policy':prod['policy'],'views':views,
        'matching_local_metadata':inventory,'H600_full_candidate_metadata':found,
        'status':'cache_export_required' if not found else 'inspect_matching_metadata',
        'frozen_cases':{'V06_control':{'YOLO_scale':1,'RT_weight':4,'DEIM_weight':0},
                        'V06_DEIM_N1':{'YOLO_scale':10/11,'RT_weight':4,'DEIM_weight':1},
                        'V06_DEIM_N4':{'YOLO_scale':7/11,'RT_weight':4,'DEIM_weight':4}},
        'DEIM':{'checkpoint_sha256':json.loads((JOB/'deim-candidates/native/report.json').read_bytes())['checkpoint_sha256'],
            'cache':str(JOB/'deim-candidates/native/candidates.json.gz'),'class_aware_nms':.7},
        'scope':'All full checkpoints trained on H600. Transfer/mechanism diagnostic only; no tuning, no independent generalization claim.',
        'forward_passes_if_all_missing':sum(r['forward_passes'] for r in views),
        'execution':'Deferred until GPU free. Do not interrupt RF. First inspect Windows-side existing metadata; pull exact valid caches before scheduling inference.'}
    save(output,result);print(result['status'],len(found),'matching H600 raw candidate reports')


def replay(cache_map,output):
    if output.exists():raise FileExistsError(output)
    prod,expected=production();d=load();specs={r['channel']:r for r in prod['members']}
    supplied=json.loads(cache_map.read_bytes());required=set(FULL)|{'RTfull'}
    if set(supplied)!=required:raise ValueError('Require exact seven full YOLO views plus RTfull; no Test1000 entries')
    banks={c:d['members'][c] for c in specs if c not in FULL};identity={}
    for c,entry in supplied.items():
        p=Path(entry['cache']);rp=Path(entry['report']);r=json.loads(rp.read_bytes())
        family=FULL.get(c,'RTfull')
        if r.get('scope')=='test' or r['checkpoint_sha256']!=expected[family]:raise ValueError('Wrong scope/checkpoint: '+c)
        if r.get('images',r.get('image_count'))!=600 or r['candidate_sha256']!=sha(p):raise ValueError('Wrong count/hash: '+c)
        if c in specs:
            for k in ['imgsz','flip','grid']:
                if r[k]!=specs[c][k]:raise ValueError('Wrong view '+k+': '+c)
            if r['inference_options']['max_det']!=1000:raise ValueError('Require raw YOLO candidates, not final top100')
        elif r['prediction_options']['max_det']!=300 or r['prediction_options']['imgsz']!=1024:
            raise ValueError('Require RTfull1024 raw300')
        bank=read_rows(p)
        if set(bank)!=set(d['stems']):raise ValueError('Wrong H600 image stems: '+c)
        banks[c]=bank;identity[c]={'cache':str(p),'sha256':sha(p),'report':str(rp),'report_sha256':sha(rp)}
    rt={s:nms(rows,.7) for s,rows in banks['RTfull'].items()}
    deim={s:nms(rows,.7) for s,rows in d['native'].items()}
    output.mkdir(parents=True);cases={};pred={}
    for name,dw in [('V06_control',0),('V06_DEIM_N1',1),('V06_DEIM_N4',4)]:
        bank={}
        for s in d['stems']:
            per=[banks[c][s] for c in specs]+[rt[s]]
            weights=[specs[c]['weight']*(11-dw)/11 for c in specs]+[4]
            if dw:per.append(deim[s]);weights.append(dw)
            bank[s]=submit(fuse(per,.75,weights),0)
        pred[name]=bank;path=output/(name+'.json.gz');cache(path,bank)
        cases[name]={'DEIM_weight':dw,'YOLO_budget':11-dw,'RT_weight':4,'metrics':metrics(d['truth'],bank),
            'prediction_sha256':sha(path),'exit_code':0}
    from r11_candidate_eval import _unique_gt_hits
    from r9_cpu.util import same_class_iou
    from r11_rt_views import _hit_correlation
    for name in cases:cases[name]['delta_pp']=100*(cases[name]['metrics']['mAP50-95']-cases['V06_control']['metrics']['mAP50-95'])
    deim_submitted={s:submit(v,0) for s,v in deim.items()}
    unique=_unique_gt_hits(d['truth'],pred['V06_control'],deim_submitted,thresholds=(.5,.75,.9,.95))
    for row in unique.values():
        for band in [row['total'],*row['by_normalized_gt_area'].values()]:
            band['common_misses']=band['ground_truth']-band['reference_hits']-band['unique_hits']
    overlap={str(t):{'DEIM_boxes':0,'overlapping_V06_same_class':0} for t in [.5,.75,.9]}
    for s in d['stems']:
        mat=same_class_iou(pred['V06_control'][s],deim_submitted[s])
        best=mat.max(1) if mat.shape[1] else np.zeros(len(deim_submitted[s]))
        for t in [.5,.75,.9]:
            overlap[str(t)]['DEIM_boxes']+=len(best)
            overlap[str(t)]['overlapping_V06_same_class']+=int((best>=t).sum())
    save(output/'comparison.json',{'protocol':'mmd-r13-v06-frozen-transfer-v1','cases':cases,
        'candidate_identity':identity,'production_manifest_sha256':sha(PRODUCTION),
        'DEIM_unique_vs_V06':unique,'DEIM_redundancy_vs_V06_top100':overlap,
        'hit_correlation':_hit_correlation(d['truth'],pred['V06_control'],deim_submitted),
        'scope':'Train2000 overlaps H600: deployment diagnostic only; parameters frozen independently. Test1000 not read.'})


def export(a):
    """Deferred, explicit GPU action; never called by audit/replay."""
    from types import SimpleNamespace
    import r4b_collect_candidates as collector
    from r8_f3 import checked_full
    from r7_f2_runtime import completed_checkpoint
    from r10_rtdetr_full import configure
    from r10_joint_submission import rt_checkpoint
    prod,expected=production()
    checkpoints={'r0_full':a.r0_checkpoint,'b2long_full':a.b2long_checkpoint,'r1_full':a.r1_checkpoint}
    for family,p in checkpoints.items():
        actual=completed_checkpoint(p)[0] if family=='r1_full' else checked_full(p,family)[0]
        if actual!=expected[family]:raise ValueError('Checkpoint differs from V06: '+family)
    rtargs=SimpleNamespace(rt_kind='full',rt_run=a.rt_run,train_dataset=a.dataset,
        rt_initial_weights=Path('weights/pretrained/rtdetr-l.pt'),training_exit=a.rt_training_exit)
    rtinfo=rt_checkpoint(rtargs)
    if rtinfo['checkpoint_sha256']!=expected['RTfull']:raise ValueError('RT checkpoint differs from V06')
    specs={r['channel']:r for r in prod['members'] if r['channel'] in FULL}
    recipe={'version':'r13-v06-h600-diagnostic-v1','configuration_sha256':sha(PRODUCTION),
        'runtime_sha256':collector.runtime_sha256(Path('.')),
        'channels':{c:collector.Channel(FULL[c],r['imgsz'],r['flip'],r['grid']) for c,r in specs.items()}}
    old={family:collector.WEIGHTS.get(family) for family in checkpoints}
    previous_root=collector.candidate_root
    collector.candidate_root=lambda output,_recipe:output/'candidates'
    try:
        for family,p in checkpoints.items():collector.WEIGHTS[family]=(p,expected[family])
        for c in specs:
            collector.collect_channel('holdout',c,a.dataset,a.output,'0',a.stop_file,recipe)
    finally:
        collector.candidate_root=previous_root
        for family,value in old.items():
            if value is None:collector.WEIGHTS.pop(family,None)
            else:collector.WEIGHTS[family]=value
    rt=configure()
    args=SimpleNamespace(name=a.rt_run,dataset=a.dataset,weights=Path('weights/pretrained/rtdetr-l.pt'),
        scope='holdout',smoke_preview=False,output=a.output/'RTfull',stop_file=a.stop_file)
    rt.collect(args,Path('runs/rgbdt')/a.rt_run)
    root=a.output/'candidates'
    mapping={c:{'cache':str(root/(c+'.json.gz')),'report':str(root/(c+'.json'))} for c in specs}
    mapping['RTfull']={'cache':str(a.output/'RTfull/candidates.json.gz'),'report':str(a.output/'RTfull/report.json')}
    save(a.output/'cache_map.json',mapping)
    save(a.output/'scope.json',{'scope':'H600 training-overlap diagnostic only','production_sha256':sha(PRODUCTION),
        'checkpoints':expected,'exporter_sha256':sha(Path(__file__)),
        'test_data_accessed':False,'exit_code':0})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['audit','replay','export'])
    p.add_argument('--cache-map',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--dataset',type=Path,default=Path('datasets/Train2000'));p.add_argument('--stop-file',type=Path)
    p.add_argument('--r0-checkpoint',type=Path,default=Path('runs/rgbdt/mmd-r8-e1-R0-full-20261126-180534-train/weights/last.pt'))
    p.add_argument('--b2long-checkpoint',type=Path,default=Path('runs/rgbdt/mmd-r8-e1-B2Long-full-20261126-180534-train/weights/last.pt'))
    p.add_argument('--r1-checkpoint',type=Path,default=Path('runs/rgbdt/mmd-r7-r1-full-20261125-223518-r1-train/weights/last.pt'))
    p.add_argument('--rt-run',default='mmd-r10-rtdetr-full-20261127-082551-train')
    p.add_argument('--rt-training-exit',type=Path)
    a=p.parse_args()
    if a.phase=='audit':audit(a.output)
    elif a.phase=='export':
        if a.rt_training_exit is None:p.error('export requires the successful RTfull training exit file via --rt-training-exit')
        export(a)
    elif a.cache_map is None:p.error('replay requires --cache-map')
    else:replay(a.cache_map,a.output)
