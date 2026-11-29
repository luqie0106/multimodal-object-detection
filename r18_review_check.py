"""Hidden-CUDA final-review regression and actual closed RF stage verification."""
import argparse
import json
import os
from pathlib import Path, PureWindowsPath
import sys
import unittest

import r18_cascade as cascade
import r18_handoff as handoff


def actual_rf_stages():
    job=Path('runs/val/mmd-r15-jobs/job-'+handoff.JOB_ID).resolve()
    task='rf-large-1400';reader=handoff.Reader(job)
    stages=reader.json('stages.json')
    before={}
    timestamps={}
    names=[task+'/evidence/stages.json']
    for suffix in handoff.STAGES:
        label=task+'-'+suffix
        prefix=task+'/evidence/logs/'+PureWindowsPath(stages[label]['logs']).name+'/'
        names.extend(prefix+n for n in ('process.json','exit_code.txt','stdout.log','stderr.log'))
        process=reader.json(prefix+'process.json')
        timestamps[label]={k:process[k] for k in ('StartedUtc','EndedUtc')}
    for name in names:before[name]=reader.hash(name)
    handoff.stages_check(reader,task,stages)
    after_reader=handoff.Reader(job)
    after={name:after_reader.hash(name) for name in names}
    if before!=after:raise ValueError('Closed RF stage evidence changed')
    # Prove the known old snapshot using the original bytes, without reading weights.
    index=reader.json(task+'/artifact_index.json')
    snapshot=reader.hash(task+'/evidence/stages.json')
    previous=handoff.legacy_stages_snapshot(job/task,index,'evidence\\stages.json',snapshot)
    if previous!=index['files']['evidence\\stages.json']:raise ValueError('RF legacy snapshot proof differs')
    return {'passed':True,'task':task,'stages':len(handoff.STAGES),'timestamps':timestamps,
        'originals_preserved':True,'stage_file_hashes':before,'legacy_snapshot':previous,
        'weights_read':False,'models_loaded':False,'scoring_executed':False}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    if sys.version_info[:2]!=(3,10) or os.name!='nt':raise RuntimeError('Requires actual Windows target Python3.10')
    from r17_astra_cpu import constrain
    before=constrain()
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    suite=unittest.defaultTestLoader.discover('tests',pattern='test_r18_review_fixes.py')
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    rf=actual_rf_stages()
    report={'passed':result.wasSuccessful(),'tests_run':result.testsRun,
        'failures':[(str(t),s) for t,s in result.failures],'errors':[(str(t),s) for t,s in result.errors],
        'python':sys.version,'executable':sys.executable,'before':before,'actual_rf_stages':rf,
        'cuda_initialized':torch.cuda.is_initialized(),'cuda_admitted':False,
        'recipe_sha256':cascade.sha(cascade.RECIPE),'runtime_sha256':cascade.sha(cascade.__file__),
        'handoff_sha256':cascade.sha(handoff.__file__),
        'not_executed':['detector CPU Smoke','8400 update regression','CUDA','scoring','weight loading']}
    cascade.write(a.output,report)
    if torch.cuda.is_initialized():raise RuntimeError('Unexpected CUDA initialization')
    raise SystemExit(0 if result.wasSuccessful() else 1)
