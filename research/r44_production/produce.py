"""Fuse six frozen R44 candidates from existing Test caches and isolate replay."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time
from zipfile import ZipFile
from research.r44_production.common import ROOT,OPS,frozen,cases,official,read,save,sha,checked,validate_export
from research.r44_production.fusion import predict_r44
from research.r44_production.package import build
from research.r43_production.package import encode


def main():
    assert os.name=='nt';start=time.monotonic();f,seal=frozen(require_adaptation=True);recipes=cases(f);_,ids,stems=official()
    adaptation=read(OPS/'adaptation/report.json')
    import joblib
    import r15_score as P
    import r29_astra_production as B
    import r32_cross_fusion as F
    from r32_production import base,R29,text
    from r38_round8_production_contracts import validate_candidate
    from r38_r39_evaluate import unpack
    from research.r43_production.fusion import predict_c4
    from r9_cpu.d2_rt_duplicates_lib import nms
    from r24_data import write_predictions
    from make_results_zip import write_archive
    from r32_cross_package import results_audit
    from r4b_submission import verify_package
    from threadpoolctl import threadpool_limits
    F.runtime();old=read(ROOT/'mmd_r38_round8_production.json');src=read(ROOT/old['production_sources']['path'])
    reports={};native={}
    for n in ('C3','Best','Final'):
        reports[n],rows=validate_candidate(n,ROOT/old['test_assets'][n]['path']);native[n]=unpack(rows)
    reports['C4'],rows=validate_export();native['C4']=unpack(rows)
    _,ss,weights,builder,_=base(R29,B);assert ss==stems
    r34=read(ROOT/'mmd_r34_production.json');banks={}
    for n,r in r34['cached_sources'].items():banks[n]=P.read_candidate_rows(checked(ROOT/r['path'],r['sha256']),stems)
    rep=read(ROOT/r34['native_cache']/'report.json');banks['R34']=P.read_candidate_rows(checked(ROOT/r34['native_cache']/'candidates.json.gz',rep['candidate_sha256']),stems)
    oldhead=F.load_full(ROOT/src['postprocessing']['head']['path']);ww=[*weights,.5,.5,4,4]
    assert ww==[r['weight'] for r in src['ordered_baseline']]
    heads={'TransferExpanded':oldhead};records={}
    for context,rec in adaptation['heads'].items():
        path=Path(rec['path']);path=path if path.is_absolute() else ROOT/path
        checked(path,rec['sha256']);head=joblib.load(path);assert head.n_features_in_==35
        heads[context]=head;records[context]=rec
    # Seal actual deployment heads and all test-cache identities before generating any new TXT.
    binding=dict(recipe_sha256=seal['recipe_sha256'],heads=records,old_head=src['postprocessing']['head'],
        native={n:dict(candidate_sha256=r['candidate_sha256'],checkpoint_sha256=r['checkpoint_sha256']) for n,r in reports.items()},
        adaptation_report_sha256=sha(OPS/'adaptation/report.json'),created_unix=time.time(),model_forwards=0)
    sealpath=OPS/'deployment-binding.json'
    if sealpath.exists():
        prior=read(sealpath)
        for k in ('recipe_sha256','heads','old_head','native','adaptation_report_sha256'):assert prior[k]==binding[k]
    else:save(sealpath,binding)
    with threadpool_limits(limits=2):prepared={s:[*builder(s),*[nms(banks[n][s],.7) for n in ('R6','R7','XFinal','R34')]] for s in stems}
    oldrecipes=read(ROOT/'research/r43_production/recipes.json')
    for context in f['contexts']:
        p=ROOT/'runs/ops/r43-production/delivery'/context;v=read(p/'final_validation.json');checked(p/'results.zip',v['results_sha256'])
        with ZipFile(p/'results.zip') as z,threadpool_limits(limits=2):
            for s in stems[::125]:assert text(predict_c4(prepared[s],ww,{n:b[s] for n,b in native.items()},oldrecipes['versions'][context],oldhead))==z.read(s+'.txt'),(context,s)
    out=OPS/'delivery';out.mkdir(exist_ok=True);done={}
    for version,case in recipes.items():
        dest=out/version
        if dest.exists():
            d=read(dest/'final_validation.json');assert d['recipe_sha256']==seal['recipe_sha256'] and d['exit_code']==0
            checked(dest/'results.zip',d['results_sha256']);checked(dest/'project_version.zip',d['project_sha256']);done[version]=d;continue
        stage=out/(version+'.partial');stage.mkdir(exist_ok=False);began=time.time()
        method=case['method'];context=case['base_version'];head=heads['TransferExpanded'] if method=='TransferExpanded' else heads[context]
        record=src['postprocessing']['head'] if method=='TransferExpanded' else records[context]
        def one(s):return s,predict_r44(prepared[s],ww,{n:b[s] for n,b in native.items()},case,head)
        with threadpool_limits(limits=2),ThreadPoolExecutor(max_workers=4) as pool:bank=dict(pool.map(one,stems))
        write_predictions(stage/'fused_predictions.json.gz',bank);write_archive(bank,stage/'results.zip');audit=results_audit(stage/'results.zip',stems)
        with ZipFile(stage/'results.zip') as z:assert all(z.read(s+'.txt')==text(bank[s]) for s in stems)
        manifest=dict(version=version,case=case,recipe_sha256=seal['recipe_sha256'],deployment_binding_sha256=sha(sealpath),
            resolved_streams=seal['resolved_versions'][version],head=record,head_features=32 if method=='TransferExpanded' else 35,
            native=binding['native'],baseline_migration_images=8,detector_forwards=0,
            archive_sha256=sha(stage/'results.zip'),prediction_sha256=sha(stage/'fused_predictions.json.gz'),manual_submission_only=True,**audit)
        files=build(version,case,reports,seal,record);files['submission_manifest.json']=encode(manifest)
        files['SHA256.json']=encode({n:dict(bytes=len(b),sha256=hashlib.sha256(b).hexdigest()) for n,b in files.items()})
        B.write_project(stage/'project_version.zip',version,files);assert verify_package(stage/'project_version.zip')==(version,len(files))
        extracted=stage/'package-check';extracted.mkdir()
        with ZipFile(stage/'project_version.zip') as z:z.extractall(extracted)
        env=dict(os.environ);env.pop('PYTHONPATH',None);env['PYTHONDONTWRITEBYTECODE']='1';env['CUDA_VISIBLE_DEVICES']='-1'
        replay_zip=stage/'replay-results.zip'
        with (stage/'replay.stdout.log').open('wb') as so,(stage/'replay.stderr.log').open('wb') as se:
            run=subprocess.run([sys.executable,'-B',str((extracted/version/'replay.py').resolve()),'--assets-root',str(ROOT),'--output',str(replay_zip.resolve())],cwd=extracted/version,env=env,stdout=so,stderr=se)
        assert run.returncode==0,('Isolated replay failed',version)
        with ZipFile(stage/'results.zip') as a,ZipFile(replay_zip) as b:assert set(a.namelist())==set(b.namelist()) and all(a.read(n)==b.read(n) for n in a.namelist())
        d=dict(version=version,recipe_sha256=seal['recipe_sha256'],exit_code=0,**audit,
            results_sha256=sha(stage/'results.zip'),results_bytes=(stage/'results.zip').stat().st_size,
            project_sha256=sha(stage/'project_version.zip'),project_bytes=(stage/'project_version.zip').stat().st_size,project_files=len(files),
            isolated_replay_images=1000,isolated_replay_exit=run.returncode,detector_forwards=0,head_features=manifest['head_features'],
            started_unix=began,finished_unix=time.time())
        save(stage/'submission_manifest.json',manifest);save(stage/'final_validation.json',d);stage.rename(dest);done[version]=d
        save(out/'progress.json',done);print(version+' produced, validated and independently replayed',flush=True)
    for p,h in seal['preserved'].items():checked(ROOT/p,h)
    save(out/'complete.json',dict(versions=done,recipe_sha256=seal['recipe_sha256'],recommended_order=f['recommended_order'],
        preserved_champions=f['preserved_champions'],detector_forwards=0,test_parameter_selection=False,automatic_submission=False,seconds=time.monotonic()-start,exit_code=0))

if __name__=='__main__':main()
