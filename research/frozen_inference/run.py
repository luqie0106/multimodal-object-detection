"""Persisted A-independent, B-score-before-C serial execution. No production or training."""
import datetime,hashlib,json,os,pathlib,signal,subprocess,time,traceback
ROOT=pathlib.Path('/home/luqie/projects/mmd');O=ROOT/'runs/ops/frozen-inference-20261211';S=O/'source'
GPU=ROOT/'.r45-envs/ltdetr/bin/python';CPU=ROOT/'runs/ops/r45-production-20261207/prodenv/bin/python'
start=time.monotonic();receipt=dict(experiment='frozen-inference-20261211-BC',source_commit=(O/'BC-source-commit.txt').read_text().strip(),started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),stages=[],test_reads=0,training=False,production=False)

def write(name,obj):(O/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def stage(name,cmd,gpu=False,timeout=2400):
    env=os.environ.copy()
    env.update(OMP_NUM_THREADS='2' if gpu else '1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMBA_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',LIGHTLY_TRAIN_EVENTS_DISABLED='1',NO_ALBUMENTATIONS_UPDATE='1')
    if not gpu:env['CUDA_VISIBLE_DEVICES']=''
    t=time.monotonic();write('current_stage.json',dict(stage=name,started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    try:
        with (O/(name+'.stdout.log')).open('x') as out,(O/(name+'.stderr.log')).open('x') as err:
            p=subprocess.Popen(['/usr/bin/time','-v','-o',str(O/(name+'.resources.txt')),*map(str,cmd)],cwd=ROOT,env=env,stdout=out,stderr=err,start_new_session=True)
            try:p.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid,signal.SIGKILL);p.wait()
                raise
        r=dict(stage=name,exit_code=p.returncode,wall_s=time.monotonic()-t)
    except Exception as e:r=dict(stage=name,exit_code=1,error=repr(e),wall_s=time.monotonic()-t)
    receipt['stages'].append(r);write('execution-BC.json',receipt);print(json.dumps(r),flush=True)
    return r['exit_code']==0

def score(task,candidates=None,route=None,out=None):
    cmd=[CPU,'-B','-u',S/'score.py','--task',task,'--root',ROOT,'--views',ROOT/'runs/ops/flip-tta-20261211/views','--closeout',ROOT/'runs/ops/ecdet-closeout-fusion-20261210','--out',out or O/(task+'-score')]
    if candidates:cmd+=['--candidates',candidates]
    if route:cmd+=['--route',route]
    return stage(task+'-score',cmd)

try:
    if stage('B-gpu',[GPU,'-B','-u',S/'gpu_views.py','--task','B','--out',O/'B-view'],True,timeout=630):
        score('B',O/'B-view/candidates.json.gz')
    # A negative or engineering-failed B does not change C's frozen design or block its independent test.
    if score('route',out=O/'C-route'):
        route=O/'C-route/route.json'
        if json.loads(route.read_text()):
            if stage('C-gpu',[GPU,'-B','-u',S/'gpu_views.py','--task','C','--route',route,'--out',O/'C-view'],True,timeout=330):
                score('C',O/'C-view/candidates.json.gz',route)
        else:receipt['C_decision']='stop-no-eligible-inference-visible-route'
except BaseException as exc:receipt.update(error=repr(exc),traceback=traceback.format_exc())
finally:
    receipt.update(finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),wall_s=time.monotonic()-start,exit_code=0 if receipt['stages'] and all(r['exit_code']==0 for r in receipt['stages']) and 'error' not in receipt else 1)
    receipt['status']='complete' if receipt['exit_code']==0 else 'partial-engineering-failure'
    write('complete-BC.json',receipt)
raise SystemExit(receipt['exit_code'])
