"""Sequential V24--V27 CPU fusion, validation and paired packaging, one version at a time."""
import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import time
from zipfile import ZipFile

from r38_round8_production_contracts import ROOT,OPS,FREEZE,load,official,sha,read,checked,save,validate_candidate


def encoded(v):return json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False).encode()


def package_files(sources):
    from r38_round8_compact import files
    return files(sources)


def main(authorized):
    assert authorized and os.name=='nt'
    start=time.monotonic();f,src=load();identity,ids,stems=official()
    import r15_score as P
    import r32_cross_fusion as F
    import r29_astra_production as B
    from r32_production import base,R29,text
    from r9_cpu.d2_rt_duplicates_lib import nms
    from r38_round8_fusion import predict
    from r38_r39_credit import credited
    from r38_r39_evaluate import unpack
    from postproc_eval import fuse
    from r24_data import write_predictions
    from make_results_zip import write_archive
    from r32_cross_package import results_audit
    from r4b_submission import verify_package
    from threadpoolctl import threadpool_limits,threadpool_info
    import psutil
    F.runtime();psutil.Process().nice(psutil.NORMAL_PRIORITY_CLASS)
    out=ROOT/f['output_root'];out.mkdir(parents=True,exist_ok=True)
    reports={};new={}
    for p in ('C3','Best','Final'):
        reports[p],rows=validate_candidate(p,ROOT/f['test_assets'][p]['path'])
        new[p]=unpack(rows)
    # Reuse old caches and four windows; no detectors run here.
    _,ss,weights,builder,base_manifest=base(R29,B);assert ss==stems
    old=read(ROOT/'mmd_r34_production.json');oldbank={}
    for name,r in old['cached_sources'].items():oldbank[name]=P.read_candidate_rows(checked(ROOT/r['path'],r['sha256']),stems)
    rep=read(ROOT/old['native_cache']/'report.json')
    oldbank['R34']=P.read_candidate_rows(checked(ROOT/old['native_cache']/'candidates.json.gz',rep['candidate_sha256']),stems)
    head=F.load_full(ROOT/src['postprocessing']['head']['path'])
    ww=[*weights,.5,.5,4,4]
    assert ww==[r['weight'] for r in src['ordered_baseline']]
    prepared={}
    with threadpool_limits(limits=2):
        for i,s in enumerate(stems):
            native={k:nms(b[s],.7) for k,b in oldbank.items()}
            prepared[s]=[*builder(s),native['R6'],native['R7'],native['XFinal'],native['R34']]
    # Bounded code-migration check on eight fixed official IDs, not parameter selection.
    previous=checked(ROOT/src['baseline']['results']['path'],src['baseline']['results']['sha256'])
    with ZipFile(previous) as z,threadpool_limits(limits=2):
        for s in stems[::125]:
            per=prepared[s]
            assert text(credited(fuse(per,.75,ww),per[16],per[17],head))==z.read(s+'.txt'),('V20 migration',s)
    files=package_files(reports);validations={}
    for v,case in f['versions'].items():
        dest=out/v
        if dest.exists():
            done=read(dest/'final_validation.json');assert done['freeze_sha256']==FREEZE and done['exit_code']==0
            checked(dest/'results.zip',done['results_sha256']);checked(dest/'project_version.zip',done['project_sha256'])
            assert verify_package(dest/'project_version.zip')[0]==v
            results_audit(dest/'results.zip',stems);validations[v]=done;continue
        # Complete and publish this version before beginning any next-version fusion.
        stage=out/(v+'.partial');stage.mkdir(exist_ok=False);began=datetime.now(timezone.utc).isoformat()
        def one(s):
            per=prepared[s]
            return s,predict(per,ww,{p:new[p][s] for p in case['additions']},case['additions'],per[16],per[17],head)
        with threadpool_limits(limits=2),ThreadPoolExecutor(max_workers=4) as pool:
            bank=dict(pool.map(one,stems))
        write_predictions(stage/'fused_predictions.json.gz',bank);write_archive(bank,stage/'results.zip')
        audit=results_audit(stage/'results.zip',stems)
        with ZipFile(stage/'results.zip') as z:assert all(z.read(s+'.txt')==text(bank[s]) for s in stems)
        manifest=dict(schema='mmd-r38-round8-submission-v1',version=v,recipe=case,freeze_sha256=FREEZE,
            source_manifest_sha256=f['production_sources']['sha256'],baseline_v20_results_sha256=src['baseline']['results']['sha256'],
            new_candidates={p:dict(checkpoint_sha256=r['checkpoint_sha256'],candidate_sha256=r['candidate_sha256'],report_sha256=sha(ROOT/f['test_assets'][p]['path']/'report.json')) for p,r in reports.items()},
            full_head_sha256=src['postprocessing']['head']['sha256'],witnesses=src['postprocessing']['witnesses'],
            archive_sha256=sha(stage/'results.zip'),prediction_sha256=sha(stage/'fused_predictions.json.gz'),
            v20_migration_images=8,manual_submission_only=True,**audit)
        package=dict(files);package['submission_manifest.json']=encoded(manifest)
        from r38_round8_compact import replay_spec
        package['replay.json']=encoded(replay_spec(v,reports))
        package['README.md']=(f'# {v}: frozen R38 x Round8 production\n\n'
            'The immutable mmd_r38_round8_production.json defines V24--V27. This version uses '+json.dumps(case['additions'])+'.\n'
            'Full V20 base is retained, including 4000 sealed W views before global top100, original R6/R7 witnesses and full RealCredit deployment head.\n'
            'Offline exact replay: python replay.py --assets-root C:/Users/96451/projects/mmd --output results.zip (new output path). '
            'Use requirements-cpu.txt and external SHA-bound caches, 4000 W views, official identity and full head listed in replay.json. '
            'All four versions share the same three native parent exports. The packaged runtime copies the executed numerical function bodies; function_sources.json records source hashes.\n'
            'Restore external hash-bound checkpoints, original candidate caches and official Test1000 data/identity. Model tensors and competition images are excluded from the code archive. '
            'To rebuild a missing new parent, run native_export.py --parent C3|Best|Final --checkpoint PATH --test-root PATH --identity PATH --output NEW_DIR in requirements-gpu.txt environment. '
            'One DEIMv2 engine source tree with the signed compatibility patch is included, together with original model configs and RGBIR glue. '
            'Historical detector native candidates are external required inputs, not regenerated by this compact package. Their models, checkpoint SHA and source identity are recorded in production_sources.json.\n'
            'Only the team captain submits results.zip and its paired project_version.zip. No automatic submission, training, selection, or parameter adjustment.\n').encode()
        package['SHA256.json']=encoded({n:dict(bytes=len(b),sha256=sha256(b).hexdigest()) for n,b in package.items()})
        assert len(package)<800 and not any(n.endswith(('.zip','.gz','.pth','.pt','.joblib')) for n in package)
        B.write_project(stage/'project_version.zip',v,package)
        assert verify_package(stage/'project_version.zip')==(v,len(package))
        # Actual isolated package execution: no source repository on sys.path.
        import subprocess,sys
        extracted=stage/'package-check';extracted.mkdir()
        with ZipFile(stage/'project_version.zip') as z:z.extractall(extracted)
        replay_zip=stage/'replay-results.zip'
        env=dict(os.environ);env.pop('PYTHONPATH',None);env['PYTHONDONTWRITEBYTECODE']='1'
        with (stage/'replay.stdout.log').open('wb') as stdout,(stage/'replay.stderr.log').open('wb') as stderr:
            run=subprocess.run([sys.executable,'-B',str((extracted/v/'replay.py').resolve()),'--assets-root',str(ROOT),'--output',str(replay_zip.resolve())],
                cwd=extracted/v,env=env,stdout=stdout,stderr=stderr)
        assert run.returncode==0,('Compact package replay failed',v)
        with ZipFile(stage/'results.zip') as a,ZipFile(replay_zip) as b:
            assert set(a.namelist())==set(b.namelist()) and all(a.read(n)==b.read(n) for n in a.namelist())
        file_count=sum(p.is_file() for p in (extracted/v).rglob('*'));assert file_count==len(package)<800
        done=dict(version=v,exit_code=0,freeze_sha256=FREEZE,**audit,started_utc=began,completed_utc=datetime.now(timezone.utc).isoformat(),
            results_sha256=sha(stage/'results.zip'),results_bytes=(stage/'results.zip').stat().st_size,
            project_sha256=sha(stage/'project_version.zip'),project_bytes=(stage/'project_version.zip').stat().st_size,
            project_files=len(package),recursive_extracted_files=file_count,compact_replay_images=1000,
            compact_replay_exit_code=run.returncode,no_nested_archives=True,shared_native_candidates=True,threads=threadpool_info())
        save(stage/'submission_manifest.json',manifest);save(stage/'final_validation.json',done)
        stage.rename(dest);validations[v]=done;save(out/'progress.json',dict(completed=validations,next_version=None))
        print(v+' validated and packaged',flush=True)
        del bank
    save(out/'complete.json',dict(versions=validations,freeze_sha256=FREEZE,exit_code=0,
        native_reports=reports,seconds=time.monotonic()-start,completed_utc=datetime.now(timezone.utc).isoformat(),
        resource=dict(priority=str(psutil.Process().nice()),peak_wset=psutil.Process().memory_info().peak_wset,cpu_workers=4),
        code_sha256={n:sha(ROOT/n) for n in ('r38_round8_produce.py','r38_round8_test_export.py','r38_round8_production_contracts.py','r38_round8_fusion.py')},
        test_parameter_selection=False,model_forwards=0,automatic_submission=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--authorize-production',action='store_true');a=p.parse_args();main(a.authorize_production)
