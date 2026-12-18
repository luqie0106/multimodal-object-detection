"""No new inference. Original E05 official card, only same-family H600 comparison."""
import collections,gzip,hashlib,json,math,os,struct,sys,time
from pathlib import Path

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
sys.path.insert(0,str(REPO))
from e05_competition_eval import Box, CLASSES, iou, score_competition, top_predictions, validation_images
from r15_score import read_candidate_rows

ROOT=Path.home()/'Documents/mmd'
META=json.loads((REPO/'docs/MMD_R14_assets.json').read_text())['h600']
OLD=ROOT/'runs/val/mmd-r15-jobs/job-20261129-003315/deimv2-large-1400'
CUTOFF=struct.unpack('f',struct.pack('f',.001))[0]
KEYS=['AP50','AP75','AP90','AP95','mAP50-95']
def read(p):
    with (gzip.open(p,'rt') if p.suffix=='.gz' else p.open()) as f: return json.load(f)
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for x in iter(lambda:f.read(2**20),b''):h.update(x)
    return h.hexdigest()
def fixed_asset(k):
    s=META[k];p=ROOT/s['path']
    assert digest(p)==s['sha256']
    return p
def nms70(rows):
    # Same class iteration, sort, strict > suppression, stable score ties as pinned R9.
    out=[]
    for cat in {b.category for b in rows}:
        cand=sorted(((b,b.xyxy) for b in rows if b.category==cat),key=lambda v:-v[0].confidence)
        keep=[]
        for b,x in cand:
            if not any(iou(o,x)>.70 for o in keep):
                keep.append(x); out.append(b)
    return out
def final(rows,nms):
    return top_predictions(b for b in (nms70(rows) if nms else rows) if b.confidence>CUTOFF)
def pack(b):return [b.category,*b.xywh,b.confidence]
def metrics(data):
    return {'AP50':data['mAP50'],'AP75':data['AP75'],'AP90':data['by_iou']['0.90'],
            'AP95':data['by_iou']['0.95'],'mAP50-95':data['mAP50-95']}
def main():
    import argparse,resource
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--banks',type=Path);p.add_argument('--baseline',type=Path);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(); t=time.monotonic(); r=resource.getrusage(resource.RUSAGE_SELF)
    assert not a.out.exists()
    stems=[i.stem for i in validation_images(fixed_asset('manifest'),ROOT)]
    raw=read(fixed_asset('truth'))['truth']
    truth={k:[Box(row[0],tuple(row[1:5]),row[5]) for row in raw[k]] for k in stems}
    assert len(truth)==600 and sum(map(len,truth.values()))==4028
    old_report=read(OLD/'final/report.json')
    e05_path=REPO/'e05_competition_eval.py'
    assert digest(e05_path)=='22e1ed8895aa9081875fd4385369caa3cf64fad89a6a3bbbd102f1f57ce728a2'
    refs={'100':(OLD/'final/candidates.json.gz',old_report['candidate_sha256'])}
    if a.banks:
        for e in ('25','50'):
            d=a.banks/f'deim-e{e}'; z=read(d/'terminal.json'); alt=d/'candidates.json.gz'
            assert z['status']=='SEALED_600' and z['family']=='deim' and z['epoch']==int(e) and z['counts']==600
            refs[e]=(alt,z['sha256'])
    out={}
    if a.baseline:
        previous=read(a.baseline)
        assert previous['status']=='PASS_HISTORICAL_E100_REPLAY_ONLY' and previous['rows_600_parity_e100']
        assert previous['truth_sha256']==META['truth']['sha256'] and previous['scorer_sha256']==digest(e05_path)
        assert previous['arms']['100']['sha256']==refs['100'][1] and digest(refs['100'][0])==refs['100'][1]
        out['100']=previous['arms']['100']; del refs['100']
    for e,(path,h) in refs.items():
        assert digest(path)==h
        bank=read_candidate_rows(path,stems)
        res={}
        acceptance=read(OLD/'final/acceptance.json')['competition']
        old_score=read(OLD/'final-score/report.json')['results']
        for group,nms in [('candidate_raw',False),('candidate_nms70',True)]:
            y={k:final(v,nms) for k,v in bank.items()}
            sc=score_competition(truth,y)
            if e=='100':
                historical=read(OLD/'final-score'/'predictions'/(group+'.json.gz'))
                assert digest(OLD/'final-score'/'predictions'/(group+'.json.gz'))==old_score[group]['prediction_sha256']
                assert len(historical)==len(y)==600 and all([pack(b) for b in y[k]]==historical[k] for k in stems),group
                assert all(math.isclose(metrics(sc)[key],acceptance[group][key],rel_tol=1e-12,abs_tol=1e-12)
                           for key in KEYS),(group,metrics(sc),acceptance[group])
            res[group]=dict(metrics=metrics(sc),per_class=sc['per_class'],ten_thresholds=sc['by_iou'],rows=sum(map(len,y.values())))
        out[e]=dict(sha256=h,cases=res)
    deltas={e:{q:{k:100*(z['metrics'][k]-out['100']['cases'][q]['metrics'][k]) for k in KEYS} for q,z in item['cases'].items()}
            for e,item in out.items() if e!='100'}
    t1=time.monotonic();c=resource.getrusage(resource.RUSAGE_SELF)
    value=dict(status='SCORED_MATCHED_H600_SINGLE_FAMILY' if a.banks else 'PASS_HISTORICAL_E100_REPLAY_ONLY',
               eval='same R15 no-NMS and NMS70 × .001 (strict float32) Top100, original E05 AP 101',
               arms=out,deltas_pp=deltas,rows_600_parity_e100=True,
               truth_sha256=META['truth']['sha256'],scorer_sha256=digest(e05_path),
               reused_exact_baseline_sha256=digest(a.baseline) if a.baseline else None,images=600,gt=4028,
               cpu_seconds=c.ru_utime+c.ru_stime-r.ru_utime-r.ru_stime,wall_seconds=t1-t,
               peak_rss_platform_units=c.ru_maxrss,platform=sys.platform,
               gpu=0,test1000=False,ensembles_scored=False)
    with a.out.open('x') as f:json.dump(value,f,indent=2);f.write('\n')
    print(json.dumps({k:value[k] for k in ('status','deltas_pp','cpu_seconds','wall_seconds','rows_600_parity_e100')}))
if __name__=='__main__':main()
