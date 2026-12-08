"""Produce each frozen C4 version, verify, package and independently replay it."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time
from zipfile import ZipFile
from research.r43_production.common import ROOT,OPS,frozen,official,read,save,sha,checked,validate_export
from research.r43_production.fusion import predict_c4
from research.r43_production.package import build,encode


def main():
    assert os.name=='nt'
    start=time.monotonic();f,seal=frozen();_,ids,stems=official()
    import r15_score as P
    import r29_astra_production as B
    import r32_cross_fusion as F
    from r32_production import base,R29,text
    from r38_round8_production_contracts import validate_candidate
    from r38_r39_evaluate import unpack
    from r38_round8_fusion import predict
    from r9_cpu.d2_rt_duplicates_lib import nms
    from r24_data import write_predictions
    from make_results_zip import write_archive
    from r32_cross_package import results_audit
    from r4b_submission import verify_package
    from threadpoolctl import threadpool_limits
    F.runtime()
    old=read(ROOT/'mmd_r38_round8_production.json');src=read(ROOT/old['production_sources']['path'])
    reports={};native={}
    for n in ('C3','Best','Final'):
        reports[n],rows=validate_candidate(n,ROOT/old['test_assets'][n]['path']);native[n]=unpack(rows)
    reports['C4'],rows=validate_export();native['C4']=unpack(rows)
    _,ss,weights,builder,_=base(R29,B);assert ss==stems
    r34=read(ROOT/'mmd_r34_production.json');banks={}
    for n,r in r34['cached_sources'].items():banks[n]=P.read_candidate_rows(checked(ROOT/r['path'],r['sha256']),stems)
    rep=read(ROOT/r34['native_cache']/'report.json')
    banks['R34']=P.read_candidate_rows(checked(ROOT/r34['native_cache']/'candidates.json.gz',rep['candidate_sha256']),stems)
    head=F.load_full(ROOT/src['postprocessing']['head']['path']);ww=[*weights,.5,.5,4,4]
    assert ww==[r['weight'] for r in src['ordered_baseline']]
    with threadpool_limits(limits=2):
        prepared={s:[*builder(s),*[nms(banks[n][s],.7) for n in ('R6','R7','XFinal','R34')]] for s in stems}
    # Fixed eight-ID migration check against preserved V26; this does not choose parameters.
    prior=ROOT/'runs/ops/r38-round8-production/delivery-final/V26'
    valid=read(prior/'final_validation.json');checked(prior/'results.zip',valid['results_sha256'])
    with ZipFile(prior/'results.zip') as z,threadpool_limits(limits=2):
        for s in stems[::125]:
            per=prepared[s]
            assert text(predict(per,ww,{n:native[n][s] for n in ('C3','Best')},{'C3':4,'Best':4},per[16],per[17],head))==z.read(s+'.txt')
    out=OPS/'delivery';out.mkdir(exist_ok=True);done={}
    for v,case in f['versions'].items():
        dest=out/v
        if dest.exists():
            d=read(dest/'final_validation.json');assert d['recipe_sha256']==seal['recipe_sha256'] and d['exit_code']==0
            checked(dest/'results.zip',d['results_sha256']);checked(dest/'project_version.zip',d['project_sha256']);done[v]=d;continue
        stage=out/(v+'.partial');stage.mkdir(exist_ok=False);began=time.time()
        def one(s):return s,predict_c4(prepared[s],ww,{n:b[s] for n,b in native.items()},case,head)
        with threadpool_limits(limits=2),ThreadPoolExecutor(max_workers=4) as pool:bank=dict(pool.map(one,stems))
        write_predictions(stage/'fused_predictions.json.gz',bank);write_archive(bank,stage/'results.zip')
        audit=results_audit(stage/'results.zip',stems)
        with ZipFile(stage/'results.zip') as z:assert all(z.read(s+'.txt')==text(bank[s]) for s in stems)
        needed=set(case['additions'])|{'C4'}
        manifest=dict(version=v,case=case,recipe_sha256=seal['recipe_sha256'],resolved_streams=seal['resolved_versions'][v],
            new_candidates={n:dict(checkpoint_sha256=reports[n]['checkpoint_sha256'],candidate_sha256=reports[n]['candidate_sha256']) for n in sorted(needed)},
            full_head=src['postprocessing']['head'],baseline_v26_results_sha256=valid['results_sha256'],v26_migration_images=8,
            archive_sha256=sha(stage/'results.zip'),prediction_sha256=sha(stage/'fused_predictions.json.gz'),manual_submission_only=True,**audit)
        files=build(v,case,reports,seal);files['submission_manifest.json']=encode(manifest)
        files['SHA256.json']=encode({n:dict(bytes=len(b),sha256=hashlib.sha256(b).hexdigest()) for n,b in files.items()})
        B.write_project(stage/'project_version.zip',v,files);assert verify_package(stage/'project_version.zip')==(v,len(files))
        extracted=stage/'package-check';extracted.mkdir()
        with ZipFile(stage/'project_version.zip') as z:z.extractall(extracted)
        env=dict(os.environ);env.pop('PYTHONPATH',None);env['PYTHONDONTWRITEBYTECODE']='1';env['CUDA_VISIBLE_DEVICES']='-1'
        replay_zip=stage/'replay-results.zip'
        with (stage/'replay.stdout.log').open('wb') as so,(stage/'replay.stderr.log').open('wb') as se:
            run=subprocess.run([sys.executable,'-B',str((extracted/v/'replay.py').resolve()),'--assets-root',str(ROOT),'--output',str(replay_zip.resolve())],cwd=extracted/v,env=env,stdout=so,stderr=se)
        assert run.returncode==0,('Isolated replay failed',v)
        with ZipFile(stage/'results.zip') as a,ZipFile(replay_zip) as b:
            assert set(a.namelist())==set(b.namelist()) and all(a.read(n)==b.read(n) for n in a.namelist())
        # Pure import validation of the included C4 engine; no extra detector forward.
        check="import sys;from pathlib import Path;sys.path.insert(0,str(Path('vendor/deim').resolve()));import r12_deim_transforms;r12_deim_transforms.install();from engine.core import YAMLConfig;import native_runtime;print('C4 native imports verified; forwards=0')"
        with (stage/'native-import.stdout.log').open('wb') as so,(stage/'native-import.stderr.log').open('wb') as se:
            r=subprocess.run([str(ROOT/'.r11-envs/deim/Scripts/python.exe'),'-B','-c',check],cwd=extracted/v,env=env,stdout=so,stderr=se)
        assert r.returncode==0,('Native imports failed',v)
        d=dict(version=v,recipe_sha256=seal['recipe_sha256'],exit_code=0,**audit,
            results_sha256=sha(stage/'results.zip'),results_bytes=(stage/'results.zip').stat().st_size,
            project_sha256=sha(stage/'project_version.zip'),project_bytes=(stage/'project_version.zip').stat().st_size,
            project_files=len(files),isolated_replay_images=1000,isolated_replay_exit=run.returncode,native_import_exit=r.returncode,
            native_forwards_during_packaging=0,started_unix=began,finished_unix=time.time())
        save(stage/'submission_manifest.json',manifest);save(stage/'final_validation.json',d);stage.rename(dest);done[v]=d
        save(out/'progress.json',done);print(v+' produced, replayed and packaged',flush=True)
    save(out/'complete.json',dict(versions=done,recipe_sha256=seal['recipe_sha256'],recommended_order=f['recommended_order'],
        c4_report=reports['C4'],seconds=time.monotonic()-start,exit_code=0,automatic_submission=False,test_parameter_selection=False))


if __name__=='__main__':main()
