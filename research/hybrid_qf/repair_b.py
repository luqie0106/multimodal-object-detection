"""Cache-only diagnosis and native-preserving auxiliary replay for Hybrid-QF B."""
from collections import Counter, defaultdict
import gzip
import json
import os
from pathlib import Path
import statistics
import sys
import time

import torch
from e05_competition_eval import Box, iou, score_competition
from ecdet_adapter import nms_top100

BASE=Path('runs/research/hybrid-qf-stage-b-20261218a')
ORIG=Path('runs/research/qf-detr-20261217a/predictions.json.gz')
H=Path('runs/data/mmd-r11-coco/val.json')


def read(p):
    with (gzip.open if p.suffix=='.gz' else open)(p,'rt') as f:
        return json.load(f)


def box(r):
    return Box(int(r[0]),tuple(r[1:5]),r[5])


def replay(native, aux):
    """Preserve *both pre-competition branches*, not the old final seats."""
    if not aux:
        return native, len(native), 0
    final = nms_top100(native+aux,torch)
    ids = {id(x) for x in native}
    n = sum(id(x) in ids for x in final)
    return final,n,len(final)-n


def truth(keys):
    d=read(H)
    im={r['id']:r for r in d['images'] if Path(r['file_name']).stem in keys}
    gt={Path(f['file_name']).stem:[] for f in im.values()}
    for a in d['annotations']:
        f=im.get(a['image_id'])
        if f is None:continue
        x,y,w,h=a['bbox'];W=f['width'];Ht=f['height']
        gt[Path(f['file_name']).stem].append(Box(a['category_id'],((x+w/2)/W,(y+h/2)/Ht,w/W,h/Ht)))
    return gt


def unambiguous_pairs(g,c):
    def unique(rows):
        d=defaultdict(list)
        for r in rows:d[int(r[0]),r[5]].append(r)
        return {k:v[0] for k,v in d.items() if len(v)==1}
    a,b=unique(g),unique(c)
    return ((a[k],b[k]) for k in a.keys() & b.keys())


def summary(report):
    return {k:100*x for k,x in {'mAP':report['mAP50-95'],'AP50':report['mAP50'],'AP75':report['AP75'],
                   'AP90':report['by_iou']['0.90'],'AP95':report['by_iou']['0.95']}.items()}


def main(path):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("CPU only")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start=time.monotonic();cpu=time.process_time()
    r=read(BASE/'candidates.json.gz');prior=read(ORIG)
    assert len(r)==371 and r.keys()<=prior.keys()
    exact=sum(d['NATIVE']==prior[k][0] for k,d in r.items())
    if exact!=len(r):raise ValueError('native parity failed')
    gt=truth(r.keys());assert gt.keys()==r.keys()
    a=('NATIVE','GUIDANCE','GEOMETRY','JOINT')
    out={name:{k:[box(x) for x in d[name]] for k,d in r.items()} for name in a}
    for k,d in r.items():
        if replay(d['NATIVE'],[])[0] is not d['NATIVE']:
            raise ValueError('adapter-off bypass identity')
    selection={};row_geometry=Counter();shift=[];nt=Counter()
    for role in ('GUIDANCE','GEOMETRY','JOINT'):
        picks={};counts=Counter()
        for k,d in r.items():
            orig=d['NATIVE'];new=d[role];f,n,m=replay(orig,new)
            picks[k]=[box(x) for x in f]
            counts.update(main_kept=n, main_displaced=len(orig)-n, auxiliary_kept=m)
            for gate in (.50,.75,.90,.95):
                for g in gt[k]:
                    before=any(x.category==g.category and iou(x.xyxy,g.xyxy)>=gate for x in out['NATIVE'][k])
                    after=any(x.category==g.category and iou(x.xyxy,g.xyxy)>=gate for x in picks[k])
                    if before!=after:counts[('gained' if after else 'lost')+str(gate)]+=1
        out['NATIVE_PLUS_'+role]=picks;selection[role]=dict(counts)
    for k,d in r.items():
        for c in a:
            nt[c]+=len(d[c])
        by=defaultdict(list)
        for g in gt[k]:by[g.category].append(g)
        for raw, corrected in unambiguous_pairs(d['GUIDANCE'],d['GEOMETRY']):
            x,y=box(raw),box(corrected)
            row_geometry['matched_score_class_pairs']+=1
            shift.append(iou(x.xyxy,y.xyxy))
            eligible=by[x.category]
            if not eligible:continue
            guide_best,i=max((iou(x.xyxy,g.xyxy),i) for i,g in enumerate(eligible))
            box_best=iou(y.xyxy,eligible[i].xyxy)  # same guide-selected GT
            if guide_best>=.5:
                row_geometry['guide_on_gt50']+=1
                row_geometry['same_gt_gain']+=int(box_best>guide_best+1e-6)
                row_geometry['same_gt_loss']+=int(box_best<guide_best-1e-6)
            for gate in (.50,.75,.90,.95):
                if (guide_best>=gate)!=(box_best>=gate):
                    row_geometry[('lost_' if guide_best>=gate else 'gained_')+str(gate)]+=1
    metrics={name:summary(score_competition(gt,rows)) for name,rows in out.items()}
    orig=read(BASE/'report.json')
    if any(abs(metrics[k]['mAP']-100*orig['arms'][k]['mAP50-95'])>1e-8 for k in a):
        raise ValueError('formal arm replay drift')
    z=read(BASE/'main'/'receipt.json')['updates']
    assert len(z)==486
    dose=[]
    for it in (z[:243],z[243:]):
        dose.append(dict(updates=len(it),mean_matched=statistics.mean(t['matches'] for t in it),
                         mean_wbf_raw_queries=statistics.mean(t['foreign_queries'] for t in it),
                         mean_loss=statistics.mean(t['loss'] for t in it),
                         mean_L1=statistics.mean(t['parts'][0] for t in it),
                         mean_GIoU_loss=statistics.mean(t['parts'][1] for t in it),
                         mean_focal=statistics.mean(t['parts'][2] for t in it),
                         preclip_norm_gt_one=sum(t['gn']>1 for t in it)))
    result=dict(native_exact_images=exact,native_exact_rows=nt['NATIVE'],cached_rows=dict(nt),
                ms_scope='same NRF scene-locked H600 371 evaluation images',metrics=metrics,
                union_counts=selection,assignment_logs=dose,training_assignment_detail_available=False,
                geometry_pairs=dict(row_geometry,median_ref_to_new_iou=statistics.median(shift)),
                cpu_s=time.process_time()-cpu,wall_s=time.monotonic()-start)
    with path.open('x') as f:json.dump(result,f,ensure_ascii=False,indent=2)
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':main(Path(sys.argv[1]))

