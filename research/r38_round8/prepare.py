"""Read-only production asset inventory; no prediction loading or Test tuning."""
import os
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
if os.name!='nt':raise RuntimeError('Windows CPU only')
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import argparse
import json
import time
import r15_score as P
from research.r38_round8.increment import resource


def main(out):
    start=time.monotonic();out.mkdir(parents=True,exist_ok=False)
    assets=P.read('mmd_r29_production_assets.json');prod=P.read('mmd_r34_production.json')
    records=[]
    def check(name,path,expected=None):
        p=Path(path);r=dict(name=name,path=str(p),exists=p.is_file(),expected_sha256=expected)
        if p.is_file():
            r.update(bytes=p.stat().st_size,sha256=P.sha(p))
            if expected:assert r['sha256']==expected,('Existing asset changed',name,p)
        records.append(r)
        return r
    for r in assets['members']:
        p=r.get('path') or assets['source_roots'][r['root']]+'/'+r['id']+'.json.gz'
        check(r['id'],p,r['sha256'])
    for name,r in prod['cached_sources'].items():check(name,r['path'],r['sha256'])
    full=P.read(Path(prod['native_cache'])/'report.json')
    check('R34',Path(prod['native_cache'])/'candidates.json.gz',full['candidate_sha256'])
    check('deployment_head',prod['postprocessing']['head_path'],prod['postprocessing']['head_sha256'])
    old=Path(prod['delivery_root'])/'V20'
    manifest=P.read(old/'submission_manifest.json')
    validation=P.read(old/'final_validation.json')
    check('V20_results',old/'results.zip',manifest['archive_sha256'])
    check('V20_project',old/'project_version.zip',validation['project_sha256'])
    check('V20_manifest',old/'submission_manifest.json')
    job=Path('runs/val/mmd-r29-production/v12-v13-01')
    index=P.read(job/'shared/index.json')
    check('W_index',job/'shared/index.json')
    check('W_plan',job/'shared/plan.json',index['plan_sha256'])
    assert index['views']==4000 and len(index['shards'])==4000
    for name,h in index['shards'].items():
        p=job/'shared/views'/(name+'.json.gz')
        assert p.is_file() and P.sha(p)==h, p
    # Metadata identity only: never load candidate rows from Test1000.
    v09=P.read('runs/val/mmd-r14-v09-jobs/job-20261128-224548/V09/submission_manifest.json')
    v10=P.read(Path(assets['v10_root'])/'submission_manifest.json')
    oldcfg=P.read('mmd_r4b_frozen.json')
    checkpoints=dict(a=oldcfg['models']['a'],b=oldcfg['models']['b'],R=v09['rt_candidate'],D=v09['deim_candidate'],F=v09['rf_candidate'],W=v10['recipe']['deimv2'])
    # Keep only identity fields; original manifests remain hash-bound sources.
    def identity(v):
        if isinstance(v,dict):
            return {k:identity(x) for k,x in v.items() if any(t in k.lower() for t in ('checkpoint','model','weight','path','sha256','epoch','identity','run','architecture','modality')) and not isinstance(x,list)}
        return v
    metadata={k:identity(v) for k,v in checkpoints.items()}
    metadata['f3_reports']={}
    for root in ('runs/val/mmd-r8-f3/e1-20261126-180534','runs/val/mmd-r7-f2/r1-20261125-223518-r1'):
        for p in Path(root).glob('*.json'):
            if p.stat().st_size<4*2**20:
                metadata['f3_reports'][str(p)]=identity(P.read(p))
    # Candidate filename inventory only, bounded to existing named production caches.
    possible=[]
    for root in ('cache/route2-round8','runs/ops/r38-c3','runs/ops/r32-cross/cache'):
        for p in Path(root).rglob('*'):
            if p.is_file() and ('test' in p.as_posix().lower() or ('1280' in p.name.lower() and p.suffix=='.json')):
                possible.append(dict(path=str(p),bytes=p.stat().st_size))
    P.write(out/'report.json',dict(assets=records,W_views_verified=4000,checkpoints=metadata,
        possible_new_test_assets=possible,production_v20=prod['versions']['V20'],
        candidate_rows_loaded=0,test_images_opened=0,resource=resource(),seconds=time.monotonic()-start,
        source_sha256=P.sha(__file__),exit_code=0))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();main(a.output)
