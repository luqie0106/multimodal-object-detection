import json, os, re, signal, subprocess, sys, time
from pathlib import Path

tag, cap, *cmd = sys.argv[1:]
cap = float(cap)
d = Path(__file__).resolve().parent
prefix = d / tag
def sysout(args):
    return subprocess.check_output(args, text=True, timeout=5)
def memory_sample():
    free = int(re.search(r'free percentage: (\d+)%', sysout(['/usr/bin/memory_pressure', '-Q']))[1])
    vm = sysout(['/usr/bin/vm_stat'])
    swapout = int(re.search(r'^Swapouts:\s+(\d+)\.', vm, re.M)[1])
    return free, swapout
priority = os.getpriority(os.PRIO_PROCESS, 0)
if priority < 19:
    raise SystemExit('Not nice 19')
free, initial_swap = memory_sample()
if free < 35:
    raise SystemExit('Mac memory pressure preflight failed')
env = dict(os.environ)
for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS']:
    env[name] = '1'
env.update(CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1', OPENCV_OPENCL_RUNTIME='disabled')
start = time.monotonic()
reason = None
max_seen = 0
last_swaps = [initial_swap]
with open(str(prefix)+'.stdout.txt','w') as out, open(str(prefix)+'.stderr.txt','w') as err:
    p = subprocess.Popen(cmd, env=env, stdout=out, stderr=err, start_new_session=True)
    try:
        while True:
            pid, status, usage = os.wait4(p.pid, os.WNOHANG)
            if pid:
                break
            elapsed = time.monotonic() - start
            q = subprocess.run(['/bin/ps','-o','rss=','-p',str(p.pid)], capture_output=True, text=True)
            if q.stdout.strip():
                max_seen = max(max_seen,int(q.stdout.strip()))
            if elapsed > cap:
                reason = 'wall_cap'
            elif max_seen >= 600*1024:
                reason = 'soft_600MiB_RSS_stop'
            elif elapsed >= len(last_swaps)*4:
                free, swaps = memory_sample()
                last_swaps.append(swaps)
                if free < 30:
                    reason = 'Mac_memory_pressure'
                elif len(last_swaps) >= 3 and last_swaps[-3] < last_swaps[-2] < last_swaps[-1]:
                    reason = 'Mac_sustained_swapout_growth'
            if reason:
                try: os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError: pass
                _, status, usage = os.wait4(p.pid, 0)
                break
            time.sleep(0.25)
    except BaseException as e:
        reason = f'guard_fault:{type(e).__name__}'
        try: os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError: pass
        _, status, usage = os.wait4(p.pid, 0)
    p.returncode = os.waitstatus_to_exitcode(status)
receipt = {'job':tag,'exit':p.returncode,'stop':reason,'wall_s':round(time.monotonic()-start,3),
           'cpu_user_s':usage.ru_utime,'cpu_system_s':usage.ru_stime,'peak_rss_bytes':usage.ru_maxrss,
           'max_sampled_rss_kib':max_seen,'priority':priority,'mac_memory_and_swapout_end':memory_sample(),
           'initial_swapout_pages':initial_swap,'sampled_swapout_pages':last_swaps}
Path(str(prefix)+'.receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt), flush=True)
sys.exit(p.returncode if p.returncode >= 0 else 128-p.returncode)
