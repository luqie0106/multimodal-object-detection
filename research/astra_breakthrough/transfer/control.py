"""FIFO post-stage2 extension. Never modify other tasks or their artifacts."""
import fcntl,json,os,sys,time,subprocess,resource
from pathlib import Path
root=Path.cwd()
job=Path(__file__).resolve().parent
stage=root/'runs/research/mature-replay-20261217a/stage2'
gpu=root/'.r45-envs/ltdetr/bin/python'
cpu=root/'runs/ops/r45-production-20261207/prodenv/bin/python'
clock=time.monotonic
start=clock()
def usage():
    return sum(r.ru_utime+r.ru_stime for r in (resource.getrusage(resource.RUSAGE_CHILDREN),resource.getrusage(resource.RUSAGE_SELF)))
prior=json.loads((stage/'complete.json').read_text())
# Include the CPU check and window preparation (67s + ~3s, rounded up).
cpu_left=6000-prior['cpu_core_seconds']-90
wall_left=5400-prior['wall_seconds']-90
extra=1800
def remaining():
    return min(wall_left-(clock()-start),cpu_left-usage())+extra-8
def execute(phase,command,seconds,cuda):
    env=dict(os.environ, CUDA_VISIBLE_DEVICES='0' if cuda else '', HF_HUB_OFFLINE='1')
    for v in ('OMP','MKL','OPENBLAS','NUMEXPR','NUMBA','BLIS'):env[v+'_NUM_THREADS']='1'
    with (job/(phase+'.log')).open('xb') as out,(job/(phase+'.err')).open('xb') as err:
        opts={}
        if cuda:
            env['MMD_GPU_LOCK_FD']=str(lock.fileno())
            opts['pass_fds']=(lock.fileno(),)
        proc=subprocess.run(command,env=env,timeout=seconds,stdout=out,stderr=err,**opts)
        proc.check_returncode()
info={'stage2':prior['result'],'prior_cpu_s':prior['cpu_core_seconds'],'prior_wall_s':prior['wall_seconds'],
      'prior_gpu_s':prior['gpu_lock_seconds'],'gpu_s':0,'extension_s':extra,'preflight_charge_s':90,'result':'INCOMPLETE'}
try:
    if (job/'complete.json').exists():raise FileExistsError('Already accounted, do not relaunch')
    # One crop pass only. The queue serializes jobs, and the native lock excludes outside users.
    try:
        with (root/'runs/ops/mmd-next-stage-20261209.gpu.lock').open('a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            t=clock()
            try:
                assert remaining()>185
                apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True,timeout=5)
                if apps.strip():raise RuntimeError('Other GPU process in use')
                execute('crop',[gpu,'-Bu',job/'crop.py'],min(175,180-(clock()-t)-2),True)
            finally:info['gpu_s']=clock()-t
    except Exception as e:
        info['crop_error']=repr(e)
        print('CROP_INCOMPLETE',repr(e),flush=True)
    assert remaining()>0
    execute('score',['taskset','-c','6',cpu,'-IBu',job/'score.py'],remaining(),False)
    assert (job/'factorial.json').is_file()
    info['result']='COMPLETE'
except Exception as e:
    info['error']=repr(e)
    raise
finally:
    info.update(cpu_s=usage(),wall_s=clock()-start)
    info['added_time_used_s']=max(0.,info['wall_s']-wall_left,info['cpu_s']-cpu_left,info['prior_gpu_s']+info['gpu_s']-1800.)
    with (job/'complete.json').open('x') as f:json.dump(info,f,indent=2)
    print(json.dumps(info),flush=True)
