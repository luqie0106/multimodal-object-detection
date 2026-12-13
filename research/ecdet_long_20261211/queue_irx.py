"""One-shot handoff. Never take a lock during the gaps *inside* H."""
import json
import subprocess
import time
from stage import HERE, ROOT, HIST, PYTHON

D = HERE.parents[2]
TASK = D.name
RUN = D/'train'
OPS = ROOT/'runs/ops/training-queue'
H = ROOT/'runs/research/hdepth-residual-20261213-h1/execution.json'
CONF = HIST/'config-overlay-03/ecdet/ecdet_x_tx_1024_mmd_formal.yml'

def prepare(suffix, gpu, names):
    stages = []
    for name in names:
        argv = list(map(str,(PYTHON,'-Bu',HERE/'stage.py',name,'--run',RUN,'--config',CONF)))
        stages.append(dict(name=name,argv=argv,resume_argv=argv+['--resume']))
    spec = dict(id=TASK+suffix, authorized=True, gpu=gpu,
                authorization="R12-IRX Train1400 only, G0 within first call, Final50 and H600 only",
                directory=str(D/('job'+suffix)), cwd=str(ROOT), stages=stages, checkpoint=str(RUN/'last.pth'),
                env=dict(OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1",
                         PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false"))
    path = D/(spec['id']+'.json')
    path.write_text(json.dumps(spec,indent=2)+'\n')
    return path

if __name__=='__main__':
    paths = [prepare('',True,['train','export']),prepare('-score',False,['pool','record'])]
    print("Prepared",*paths,"waiting for completed H and service exit",flush=True)
    while True:
        state=subprocess.run(['systemctl','--user','is-active','mmd-hdepth-residual-20261213-h1.service'],
                             capture_output=True,text=True).stdout.strip()
        h=json.loads(H.read_text())
        if state=='inactive' and h.get('exit_code')==0 and h.get('end_unix'):
            break
        if state not in ('active','activating','deactivating','reloading'):
            raise SystemExit("H stopped without complete receipt; hold IRX for inspection")
        time.sleep(15)
    # FIFO worker takes the shared GPU flock, passes the fd to both native stages and
    # releases it before the CPU-only task. Failed stages pause FIFO automatically.
    for path in paths:
        subprocess.run([OPS/'q','add',path],check=True)
        print("Enqueued",time.time(),path,flush=True)
