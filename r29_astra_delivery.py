"""R29 post-execution read-only verification and evidence export. No new predictions/experiments."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import json
from pathlib import Path
import statistics
import zipfile
import numpy as np
from r24_data import read,save,sha,unpack
from e05_competition_eval import valid_box


def summary(values):
    return dict(n=len(values),sum_seconds=sum(values),mean_ms=statistics.mean(values)*1000,
                median_ms=statistics.median(values)*1000,p90_ms=float(np.quantile(values,.9))*1000,
                max_ms=max(values)*1000)


def main():
    cfg=read('r29_astra_protocol.json'); out=Path(cfg['output'])
    result=read(out/'evaluation.json'); index=read(out/'inference/index.json'); smoke=read(out/'smoke/index.json')
    plan=read(out/'plan.json'); budget=read(out/'gpu_budget.json'); diag=read(out/'diagnostics.json')
    assert index['passed'] and index['images']==600 and set(index['shards'])==set(plan)
    assert smoke['passed'] and smoke['images']==8
    assert index['source']==smoke['source']==read(out/'preflight.json')['source']
    assert index['config_sha256']==sha('r29_astra_protocol.json')==diag['config_sha256']
    assert index['plan_sha256']==sha(out/'plan.json')==diag['plan_sha256']
    for p,h in index['source'].items(): assert sha(p)==h,p
    for src in diag['sources']:
        if not src.get('unavailable'): assert sha(src['path'])==src['sha256']
    assert sha(Path(cfg['public_data'])/'baseline.json.gz')==cfg['reference_sha256']
    assert sha(out/'predictions/V10.json.gz')==cfg['reference_sha256']
    total_raw=accepted=views=0
    for stem,h in index['shards'].items():
        p=out/'inference'/f'{stem}.json.gz'; assert sha(p)==h
        r=read(p); assert r['stem']==stem and r['identity']['source']==index['source']
        assert r['identity']['plan_sha256']==index['plan_sha256'] and len(r['views'])==4
        assert r['full_parity']['max_box_px']<.01 and r['full_parity']['max_score']<1e-5
        for v in r['views'].values():
            assert len(v['raw'])==300 and sum(v['counts'].values())==300
            arr=np.asarray(v['raw']); assert arr.shape==(300,6) and np.isfinite(arr).all()
            assert (arr[:,0]>=0).all() and (arr[:,0]<12).all() and (arr[:,-1]>=0).all() and (arr[:,-1]<=1).all()
            rows=unpack({'s':v['accepted']})['s']; assert all(valid_box(b) for b in rows)
            total_raw+=len(v['raw']); accepted+=len(rows); views+=1
    assert total_raw==720000 and views==2400 and accepted==result['edge_counts']['accepted']
    cases={}
    for name,row in result['results'].items():
        pred=unpack(read(out/'predictions'/f'{name}.json.gz')); score=read(out/'scores'/f'{name}.json')
        assert set(pred)==set(plan) and sum(map(len,pred.values()))==row['rows']
        assert all(len(rr)<=100 and all(valid_box(b) for b in rr) for rr in pred.values())
        assert all(score['metrics'][k]==v for k,v in row['metrics'].items())
        cases[name]=dict(rows=row['rows'],area_restricted={k:v['metrics'] for k,v in score['area_restricted'].items()},
            prediction_sha256=sha(out/'predictions'/f'{name}.json.gz'))
    used=sum(v['seconds'] for v in budget['attempts'])
    assert all(v['finished'] for v in budget['attempts']) and used<=cfg['gpu_seconds_limit']
    job=out/'jobs/h600-01'; assert read(job/'final.json')['exit_code']==0 and read(job/'gpu_released.json')['cuda_process_exited']
    parity=dict(images=600,exact=sum(v['exact'] for v in index['parity'].values()),
        max_box_px=max(v['max_box_px'] for v in index['parity'].values()),max_score=max(v['max_score'] for v in index['parity'].values()))
    resource=dict(total_gpu_stage_seconds=used,remaining_seconds=cfg['gpu_seconds_limit']-used,
        infer_seconds=index['seconds'],allocated_mib=index['peak_allocated_bytes']/2**20,reserved_mib=index['peak_reserved_bytes']/2**20,
        all_forwards=summary([v['seconds'] for v in index['timing']]),
        full=summary([v['seconds'] for v in index['timing'] if v['view']==-1]),
        local=summary([v['seconds'] for v in index['timing'] if v['view']>=0]),
        first_forward_seconds=index['timing'][0]['seconds'],smoke_first_forward_seconds=smoke['timing'][0]['seconds'],
        reused_forwards=sum(bool(v.get('reused')) for v in index['timing']))
    save(out/'execution_audit.json',dict(passed=True,public_inputs_unchanged=True,source_exact=True,parity=parity,
        raw_local_rows=total_raw,accepted_local_rows=accepted,cases=cases,resources=resource,
        scientific_decision='A/B failed frozen V10 admission; stop; no new tuning or production',new_gpu_work=False))
    # Include all actual raw crops, predictions, logs and historical failures. Exclude synthetic fixture copies.
    files=[]
    for pat in ('*.json','objects.json.gz','inference/*','smoke/*','predictions/*','scores/*','logs/**/*','jobs/**/*','repairs/**/*'):
        files.extend(p for p in out.glob(pat) if p.is_file())
    files=sorted(set(files))
    files=[p for p in files if p.name!='execution_manifest.json']
    manifest={p.relative_to(out).as_posix():dict(bytes=p.stat().st_size,sha256=sha(p)) for p in files}
    save(out/'execution_manifest.json',dict(files=manifest,source={str(p):sha(p) for p in Path('.').glob('r29_astra_*') if p.is_file()}))
    with zipfile.ZipFile(out/'execution_evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in files+[out/'execution_manifest.json']: z.write(p,p.relative_to(out).as_posix())
    print('R29 completed evidence verified; archive: '+str(out/'execution_evidence.zip'),flush=True)


if __name__=='__main__': main()
