"""CPU-only serial systemd task chain. Never signals or reconfigures R45.

Only stdlib is imported here; every workload has its own process group and logs.
The fixed pre-workload R45 baseline is retained across all stages.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import shutil
import statistics
import subprocess
import sys
import time


def write(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def tail_updates(path):
    with path.open('rb') as f:
        f.seek(max(0, path.stat().st_size - 300000))
        rows = f.read().splitlines()
    result = []
    for row in rows:
        try:
            v = json.loads(row)
            if v.get('seconds_since_previous_update', 0) > 0:
                result.append(v)
        except ValueError:
            pass
    return result[-32:]


def memory():
    return {k: int(v.split()[0]) for k, v in
            (s.split(':', 1) for s in Path('/proc/meminfo').read_text().splitlines())}


def cpu_counters():
    result = {}
    for row in Path('/proc/stat').read_text().splitlines():
        fields = row.split()
        if fields and fields[0].startswith('cpu') and fields[0][3:].isdigit():
            v = list(map(int, fields[1:9]))
            result[int(fields[0][3:])] = (sum(v), v[3] + v[4])
    return result


def group_rss(pgid):
    total = 0
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():
            continue
        try:
            fields = (proc/'stat').read_text().rsplit(')', 1)[1].split()
            if int(fields[2]) == pgid:
                status = (proc/'status').read_text()
                if 'VmRSS:' in status:
                    total += int(status.split('VmRSS:')[1].split()[0])
        except (OSError, ValueError, IndexError):
            pass
    return total


def terminate(proc):
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGCONT)
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


def resource_policy(*, stopped, training, rss, total_elapsed, max_wall,
                    stage_elapsed, stage_wall, available, stale, n_updates,
                    median, base, stable_updates, load, spare_idle):
    if stopped: return 'stop','systemd_stop'
    if not training: return 'stop','r45_left_training'
    if rss > 5*1024**2: return 'stop','workload_rss_over_5gib'
    if total_elapsed > max_wall: return 'stop','total_wall_budget'
    if stage_elapsed > stage_wall: return 'stop','stage_wall_budget'
    if available < 3584*1024 or stale or (n_updates>=5 and median>base*1.05):
        return 'pause','resource_pressure'
    if (stable_updates>=8 and median<=base*1.02 and available>7*1024**2
            and load<4 and spare_idle>.80):
        return 'expand','observed_spare_capacity'
    return 'hold',None


def h600_budget(out, results, remaining, wall_remaining):
    """Re-estimate the finite expansion from measured admission/stage timings."""
    estimates={}
    elapsed={r['stage']:r['seconds'] for r in results}
    for stage in remaining:
        name=stage['name']
        if not name.startswith('h600-final-'):
            continue
        mode=name.removeprefix('h600-final-').removesuffix('-score')
        if name.endswith('-score'):
            scores=[r['seconds'] for r in results if r['stage'].startswith('h600-final-') and r['stage'].endswith('-score')]
            probe=elapsed.get('admission-final-'+mode+'-score',60)
            estimates[name]=statistics.median(scores) if scores else probe*75
        else:
            timing=json.loads((out/('admission-final-'+mode)/'results/Final100-timings.json').read_text())
            probe=timing[mode]
            seconds=statistics.mean(r['seconds'] for r in probe)
            if mode=='actual':
                seconds+=statistics.mean(r.get('backbone_seconds') or 0 for r in probe)
            estimates[name]=600*seconds
    total=sum(estimates.values())*1.25
    write(out/'h600-budget-estimate.json',dict(estimated_remaining_seconds_with_25pct_margin=total,
        available_chain_wall_seconds=wall_remaining,stage_seconds=estimates,
        boundary='Admission extrapolation is conservative; completed full-arm scoring timings replace subset estimates. R45 transition stops work independently.'))
    if total>wall_remaining:
        raise RuntimeError('h600_estimate_exceeds_remaining_finite_budget')


def summarize(root,out):
    env=dict(os.environ)
    for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        env[k]='1'
    with (out/'summary.stdout.log').open('a') as stdout, (out/'summary.stderr.log').open('a') as stderr:
        code=subprocess.run(['taskset','-c','6,7','nice','-n','19','ionice','-c','3',
            str(root/'.r45-envs/ltdetr/bin/python'),'-B',str(root/'research/r47/summarize.py'),
            '--run',str(out)],cwd=root,env=env,stdout=stdout,stderr=stderr,timeout=60).returncode
    (out/'summary.exit_code.txt').write_text(str(code)+'\n')
    if code:
        raise RuntimeError('incremental_summary_failed')


def main(a):
    assert sys.platform.startswith('linux')
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    root, out = a.root.resolve(), a.output.resolve()
    assert out.is_relative_to(root/'runs/ops')
    out.mkdir(parents=True, exist_ok=True)
    config = json.loads(a.config.read_text())
    update_path = Path(config['r45_updates'])
    stage_path = Path(config['r45_stage'])
    def training_active():
        return (stage_path.read_text().strip() == 'train' and
                subprocess.run(['systemctl','is-active','--quiet','mmd-r45-nvme.service']).returncode == 0)
    if not training_active():
        raise RuntimeError('r45_not_actively_training_at_start')
    rows = tail_updates(update_path)
    base = statistics.median(v['seconds_since_previous_update'] for v in rows[-16:])
    start_step = rows[-1]['step']
    start = time.monotonic()
    source_files = [p for d in ('research/r47','research/rpsb','research/r46')
                    for p in sorted((root/d).glob('*')) if p.is_file()]
    frozen_hashes = {str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in source_files}
    for p in source_files:
        target=out/'source'/p.relative_to(root)
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(p,target)
    write(out/'source-sha256.json',frozen_hashes)
    write(out/'baseline.json', dict(median_seconds=base, start_step=start_step,
          updates=rows, memory_kib=memory(), load=os.getloadavg(), config=config,
          config_sha256=hashlib.sha256(a.config.read_bytes()).hexdigest()))
    current = None
    stopped = False
    def stop(signum, frame):
        nonlocal stopped
        stopped = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    results = []
    family_threads = dict(config.get('numeric_family_threads',{}))
    previous = cpu_counters()
    cores = [6, 7]
    stable_since = start_step
    try:
        for stage_index, stage in enumerate(config['stages']):
            for name, expected in frozen_hashes.items():
                if hashlib.sha256((root/name).read_bytes()).hexdigest() != expected:
                    raise RuntimeError('source_changed:'+name)
            if stopped:
                raise RuntimeError('systemd_stop')
            if not training_active():
                raise RuntimeError('r45_left_training_before_stage')
            if stage['name'].startswith('h600-final-'):
                h600_budget(out,results,config['stages'][stage_index:],
                            config.get('max_wall_seconds',86400)-(time.monotonic()-start))
            dest = out/stage['name']
            if stage.get('reuse_from'):
                origin=Path(stage['reuse_from']).resolve(strict=True)
                if not origin.is_relative_to(root/'runs/ops') or dest.exists():
                    raise RuntimeError('invalid_or_existing_reuse_stage')
                if int((origin/'exit_code.txt').read_text().strip())!=0:
                    raise RuntimeError('cannot_reuse_failed_stage')
                report_path=origin/'results'/('score_subset.json' if stage['name'].endswith('-score') else 'complete.json')
                prior=json.loads(report_path.read_text())
                if prior.get('exit_code')!=0:
                    raise RuntimeError('cannot_reuse_incomplete_result')
                shutil.copytree(origin,dest)
                hashes={str(p.relative_to(origin)):hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in sorted(origin.rglob('*')) if p.is_file()}
                for name,expected in hashes.items():
                    if hashlib.sha256((dest/name).read_bytes()).hexdigest()!=expected:
                        raise RuntimeError('reuse_copy_hash_mismatch:'+name)
                write(dest/'reuse.json',dict(origin=str(origin),source_files_sha256=hashes,
                    inference_repeated=False,scoring_repeated=False))
                results.append(dict(stage=stage['name'],exit_code=0,seconds=prior.get('seconds',0),reused_from=str(origin)))
                write(out/'progress.json',dict(results=results))
                summarize(root,out)
                continue
            dest.mkdir(exist_ok=False)
            command = [v.replace('{root}', str(root)).replace('{out}', str(out))
                       for v in stage['argv']]
            # Device policy is fixed by the service; workloads cannot select CUDA.
            threads=len(cores)
            if stage.get('numeric_family'):
                threads=family_threads.setdefault(stage['numeric_family'],threads)
            env = dict(os.environ, **{k: str(threads) for k in
                       ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                        'NUMEXPR_NUM_THREADS', 'NUMBA_NUM_THREADS')})
            env['R47_CPU_THREADS'] = str(threads)
            write(dest/'launch.json', dict(argv=command, cores=cores, env={k:env[k]
                  for k in ('CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','HF_HUB_OFFLINE')},
                  source_hashes={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
                      for d in ('research/r47','research/rpsb','research/r46')
                      for p in sorted((root/d).glob('*')) if p.is_file()}))
            write(out/'current_stage.json', dict(stage=stage['name'], output=str(dest)))
            launched = time.monotonic()
            allocated_cores = list(cores)
            paused_at = None
            healthy = 0
            with (dest/'stdout.log').open('w') as stdout, (dest/'stderr.log').open('w') as stderr:
                current = subprocess.Popen(['taskset','-c',','.join(map(str,cores)),
                    'nice','-n','19','ionice','-c','3',*command], cwd=root, env=env,
                    stdout=stdout, stderr=stderr, start_new_session=True)
                while current.poll() is None:
                    time.sleep(10)
                    recent = tail_updates(update_path)
                    during = [r for r in recent if r['step'] > start_step]
                    latest = recent[-1]['step']
                    median = statistics.median(r['seconds_since_previous_update'] for r in during[-8:]) if during else base
                    mem = memory()
                    counters = cpu_counters()
                    idle = {}
                    for c in (6,7,10,11):
                        dt = counters[c][0]-previous[c][0]
                        idle[c] = (counters[c][1]-previous[c][1])/max(dt,1)
                    previous = counters
                    rss = group_rss(current.pid)
                    r45_stage = stage_path.read_text().strip()
                    stale = time.time()-update_path.stat().st_mtime > 180
                    row = dict(time_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
                        stage=stage['name'], r45_stage=r45_stage, r45_step=latest,
                        baseline_seconds=base, recent_median_seconds=median,
                        memory_available_kib=mem['MemAvailable'], workload_rss_kib=rss,
                        load=os.getloadavg(), cpu_idle_fraction=idle, cores=allocated_cores,
                        next_stage_cores=cores, paused=paused_at is not None)
                    with (out/'resources.jsonl').open('a') as f:
                        f.write(json.dumps(row)+'\n')
                    action,reason=resource_policy(stopped=stopped,training=training_active(),rss=rss,
                        total_elapsed=time.monotonic()-start,max_wall=config.get('max_wall_seconds',86400),
                        stage_elapsed=time.monotonic()-launched,stage_wall=stage.get('max_seconds',14400),
                        available=mem['MemAvailable'],stale=stale,n_updates=len(during),median=median,
                        base=base,stable_updates=latest-stable_since,load=os.getloadavg()[0],
                        spare_idle=min(idle.get(c,0) for c in (10,11)))
                    if action=='stop':
                        write(dest/'stopped.json', dict(reason=reason, **row))
                        raise RuntimeError(reason)
                    if action=='pause':
                        stable_since = latest
                        healthy = 0
                        if paused_at is None:
                            os.killpg(current.pid,signal.SIGSTOP)
                            paused_at=time.monotonic()
                        if time.monotonic()-paused_at > 900:
                            write(dest/'stopped.json',dict(reason='pressure_over_15min', **row))
                            raise RuntimeError('pressure_over_15min')
                    elif paused_at is not None:
                        healthy += 1
                        if healthy>=6 and mem['MemAvailable']>5*1024**2 and median<=base*1.03:
                            cores=[6,7]
                            allocated_cores=[6,7]
                            subprocess.run(['taskset','-apc','6,7',str(current.pid)],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,check=True)
                            os.killpg(current.pid,signal.SIGCONT)
                            paused_at=None
                            stable_since=latest
                    # Expand only the NEXT stage, using eight real stable R45 updates
                    # and observed idle spare CPUs. No R45 affinity is changed.
                    elif action=='expand':
                        cores=[6,7,10,11]
                code=current.returncode
            (dest/'exit_code.txt').write_text(str(code)+'\n')
            results.append(dict(stage=stage['name'],exit_code=code,seconds=time.monotonic()-launched))
            write(out/'progress.json',dict(results=results))
            current=None
            if code:
                raise RuntimeError('stage_failed:'+stage['name'])
            summarize(root,out)
        write(out/'complete.json',dict(exit_code=0,results=results,seconds=time.monotonic()-start))
        (out/'exit_code.txt').write_text('0\n')
    except BaseException as exc:
        if current is not None:
            terminate(current)
            (dest/'exit_code.txt').write_text(str(current.returncode)+'\n')
        write(out/'stopped.json',dict(reason=str(exc),results=results,seconds=time.monotonic()-start))
        (out/'exit_code.txt').write_text('75\n')
        try:
            summarize(root,out)
        except Exception as summary_error:
            write(out/'summary-error.json',dict(error=repr(summary_error)))
        sys.exit(75)


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--config',type=Path)
    p.add_argument('--systemd-receipt',action='store_true')
    args=p.parse_args()
    if args.systemd_receipt:
        write(args.output/'service-exit.json', {k:os.environ.get(k) for k in
              ('SERVICE_RESULT','EXIT_CODE','EXIT_STATUS')})
        if not (args.output/'exit_code.txt').exists():
            (args.output/'exit_code.txt').write_text(os.environ.get('EXIT_STATUS','unknown')+'\n')
    else:
        if args.root is None or args.config is None:
            p.error('--root and --config required for execution')
        try:
            main(args)
        except Exception as exc:
            args.output.mkdir(parents=True,exist_ok=True)
            write(args.output/'bootstrap-error.json',dict(error=repr(exc)))
            (args.output/'exit_code.txt').write_text('1\n')
            raise
