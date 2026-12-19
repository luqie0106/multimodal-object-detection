"""Sole operator: freeze the already completed CPU checks, never admit a GPU task."""
from pathlib import Path
import re
import sys
import runtime as R

PINS={
    'runs/research/astra-h2x-gpu-admit-20261219a/source/admit_runtime.py':
        '8c2a5f88cb7052606690a29aac6b07ab1c76cd5f1b7b51666d1a4d2e5063c17d',
    'runs/research/astra-h2x-gpu-admit-20261219a/source/admit_step.py':R.ADM_STEP_SHA,
    'runs/research/astra-h2x-gpu-admit-20261219a/source/preflight.py':
        '5e71319b937727ebede52d1e68d44269b68356d3a81ac1383ddded10961588fa',
    'runs/research/astra-h2detr-h600-prep-20261218a/h2_h600.py':
        '88995a93d20bcee3e7dfdcd5f446950ec6de9cd12f27f720b4ecec4f1b513c14',
    'runs/research/astra-h2detr-h600-prep-20261218a/native.py':
        'c3b1daa265308e099e1b869b4a9846d35696ca7af49320a3c0c2e763c224d055',
    'runs/research/astra-h2detr-h600-prep-20261218a/sealed.py':
        '419e3d76a95693a681c70b25244bfc28fa9104e2b44cc6d3359c0b58788db082',
}
FILES=('runtime.py','continuation.py','export_h600.py','score_pair.py','prepare_ready.py')

if __name__=='__main__':
    arg=sys.argv[1]
    R.must(re.fullmatch('[0-9a-f]{40}',arg) and Path(__file__).resolve().parent==R.SRC,'wrong cold source identity')
    R.parent()
    r=R.OUT/'cpu-restore.json';a=R.read(r)
    R.must(a['checkpoint_sha256']==R.INIT_SHA and a['optimizer_steps']==R.START_STEP
         and a['model_loaded'] and a['optimizer_loaded'] and a['rng_restored_cpu']
         and not a['cuda_initialized'],'missing actual native CPU restoration')
    R.publish(R.OUT/'ready.json',dict(source_commit=arg,limits=R.LIMIT,initial_sha256=R.INIT_SHA,
        absolute_target=R.TARGET,cpu_restore_sha256=R.sha(r),files={p:R.sha(R.SRC/p) for p in FILES},pins=PINS))
    print(R.sha(R.OUT/'ready.json'))
