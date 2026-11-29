"""Run only bounded R18 CPU contracts; save the actual unittest result."""
import argparse
import json
import os
from pathlib import Path
import unittest

if __name__=='__main__':
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
    import psutil
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    suite=unittest.TestSuite()
    for pattern in ('test_r18_handoff.py','test_r18_score.py','test_r18_c2.py','test_r18_control.py'):
        suite.addTests(unittest.defaultTestLoader.discover('tests',pattern=pattern))
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps({'tests_run':result.testsRun,'failures':result.failures,'errors':result.errors,
        'skipped':result.skipped,'passed':result.wasSuccessful()},default=str,indent=2))
    raise SystemExit(0 if result.wasSuccessful() else 1)
