"""Targeted Windows 48-epoch regression; reuse prior detector CPU evidence."""
import argparse
import json
import os
from pathlib import Path
import unittest


if __name__=='__main__':
    from r17_astra_cpu import constrain
    before=constrain()
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    import r18_cascade as c
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    suite=unittest.TestSuite()
    for pattern in ('test_r18_schedule.py','test_r18_control.py','test_r18_handoff.py'):
        suite.addTests(unittest.defaultTestLoader.discover('tests',pattern=pattern))
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    prior=Path('runs/ops/r18-preparation/cpu-02/check/cpu_admission.json')
    prior_recipe=Path('runs/ops/r18-preparation/recipe-before-48.json')
    old=c.read(prior_recipe);new=c.recipe()
    changes={k:{'before':old.get(k),'after':v} for k,v in new.items() if old.get(k)!=v}
    expected={'epochs','milestone_epochs','checkpoint_epochs'}
    if set(changes)!=expected:raise ValueError('Unexpected algorithmic changes outside requested schedule')
    previous=c.read(prior)
    if not previous['cpu_passed'] or previous['cuda_initialized']:raise ValueError('Prior CPU evidence invalid')
    if previous['identity']['runtime_sha256']['r18_ops.py']!=c.sha('r18_ops.py'):raise ValueError('Ops changed since actual CPU check')
    c.write(a.output,{'passed':result.wasSuccessful(),'tests_run':result.testsRun,'failures':result.failures,
        'errors':result.errors,'schedule':c.training_schedule(),'changes':changes,'before':before,
        'cuda_initialized':torch.cuda.is_initialized(),'detector_reexecuted':False,
        'reused_detector_cpu_evidence':{'path':str(prior),'sha256':c.sha(prior),'original_recipe_sha256':previous['identity']['recipe_sha256']},
        'new_recipe_sha256':c.sha(c.RECIPE),'new_runtime_sha256':c.sha('r18_cascade.py'),
        'cuda_admitted':False,'model_cpu_evidence_semantics':'original evidence retained; only schedule/endpoint regression executed'})
    raise SystemExit(0 if result.wasSuccessful() else 1)
