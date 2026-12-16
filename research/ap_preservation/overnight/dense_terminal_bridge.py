"""Overnight terminal bridge only: invoke the unchanged Dense FIFO entry once."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
from datetime import datetime, timezone

BASE = Path.home() / 'projects/mmd'
DENSE = BASE / 'runs/research/ecdet-dense-a700-20261216a'
LAUNCH = DENSE / 'dense_launch.sh'
FROZEN = 'f2b52773b2659043b03e3a9933a5303d39b21532'
UNIT = 'mmd-ecdet-dense-a700-20261216a.service'
OUT = Path(__file__).resolve().parent
CGROUP_ROOT = '/sys/fs/cgroup'  # Observe only the child's cgroup population.
KEYS = ('LoadState', 'ActiveState', 'SubState', 'MainPID', 'ControlPID',
        'ControlGroup', 'InvocationID', 'ExecMainCode', 'ExecMainStatus', 'Result')

def now():
    return datetime.now(timezone.utc).isoformat()

def write(name, value):
    p = OUT / name
    t = OUT / (name + f'.{os.getpid()}.tmp')
    with t.open('x') as f:
        json.dump(value, f, indent=2, sort_keys=True)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(t, p)
    fd = os.open(OUT, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)

def status():
    q = subprocess.run(['systemctl', '--user', 'show', UNIT,
                        *[y for k in KEYS for y in ('-p', k)]],
                       check=True, text=True, capture_output=True, timeout=12)
    state = dict(line.split('=', 1) for line in q.stdout.splitlines() if '=' in line)
    required = ('LoadState', 'ActiveState', 'MainPID', 'ControlPID')
    if not all(k in state for k in required):
        raise RuntimeError(f'Dense unit state incomplete: {state}')
    empty = state['ActiveState'] in ('inactive', 'failed') and all(
        state[k] == '0' for k in ('MainPID', 'ControlPID'))
    if empty and state.get('ControlGroup'):
        root = Path(CGROUP_ROOT)
        path = root / state['ControlGroup'].lstrip('/') / 'cgroup.events'
        try:
            info = dict(line.split() for line in path.read_text().splitlines())
        except FileNotFoundError:
            info = {'populated': '0'}  # cgroup already removed after exit
        state['cgroup_events'] = info
        empty = info.get('populated') == '0'
    return state, empty

def await_terminal():
    # Continues waiting if FIFO recovery found a pre-existing independent service.
    deadline = time.monotonic() + 12500
    stable = False
    problems = []
    while time.monotonic() < deadline:
        try:
            observed, empty = status()
            if stable and empty:
                return observed
            stable = empty
        except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
            stable = False
            problems.append(repr(exc))
            if len(problems) >= 3:
                raise RuntimeError(f'Dense terminal status unknown: {problems}') from exc
        time.sleep(2)
    raise RuntimeError('Dense terminal wait expired; do not release RF')

def existing_file(name):
    path = DENSE / name
    if not path.is_file():
        return None
    small = path.stat().st_size < 2**20
    return {'path': str(path), 'bytes': path.stat().st_size,
            'sha256': hashlib.sha256(path.read_bytes()).hexdigest() if small else None}

def main():
    os.umask(0o077)
    with (OUT/'bridge.lock').open('a+') as l:
        # Inherit the locked descriptor into dense_launch. If a legacy FIFO worker
        # dies before the independent child starts, its old launcher must release
        # this lock before a recovery is allowed to infer terminal or not started.
        fcntl.flock(l, fcntl.LOCK_EX)
        marker = OUT/'attempt_started.json'
        launch_receipt = OUT/'launcher.json'
        if not marker.exists():
            write('attempt_started.json', {'utc': now(), 'argv': ['/bin/bash', str(LAUNCH)],
                                           'deploy_source': FROZEN, 'unit': UNIT})
            try:
                pre, inactive = status()
                if not inactive or (DENSE/'claimed').exists():
                    result = {'failure': 'pre-existing Dense attempt: no new launch',
                              'preflight': pre, 'launcher_returncode': None}
                elif (DENSE/'source').read_text().strip() != FROZEN:
                    result = {'failure': 'Dense deployment source mismatch: no launch',
                              'launcher_returncode': None}
                else:
                    proc = subprocess.run(['/bin/bash', str(LAUNCH)], cwd=BASE, check=False,
                                          pass_fds=(l.fileno(),))
                    result = {'launcher_returncode': proc.returncode}
            except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
                result = {'failure': repr(exc), 'launcher_returncode': None}
            write('launcher.json', {'utc': now(), **result})
        # No repeat even if interruption happened before exec or its receipt write.
        original = json.loads(launch_receipt.read_text()) if launch_receipt.exists() else {
            'launcher_returncode': None, 'failure': 'envelope interrupted; no replay'}
        try:
            observed = await_terminal()
        except RuntimeError as exc:
            write('unsafe_terminal.json', {'utc': now(), 'unit': UNIT, 'launcher': original,
                                           'control_failure': str(exc), 'RF_release_safe': False})
            return 77
        ss = existing_file('service.receipt')
        exit_file = existing_file('systemd-run.exit')
        if ss:
            rd = (DENSE/'service.receipt').read_text()
            ss['native_terminal_fields'] = dict(line.split('=', 1) for line in rd.splitlines()
                 if line.startswith(('source=', 'result=', 'exit_code=', 'exit_status=', 'invocation=')))
        if exit_file:
            exit_file['systemd_run_returncode'] = (DENSE/'systemd-run.exit').read_text().strip()
        artifacts = {name: existing_file(name) for name in (
            'input_receipt.json', '20-step-admission.json', 'train/run_receipt.json',
            'train/last.pth', 'train/final.pth', 'final-native-ema.pth',
            'export.json', 'result.json', 'assets.json')}
        write('terminal.json', {'utc': now(), 'unit': UNIT, 'frozen_actual_source': FROZEN,
                               'launcher': original, 'terminal_status': observed,
                               'original_service_receipt': ss, 'systemd_run_exit': exit_file,
                               'preserved_artifacts': artifacts,
                               'RF_release_safe': True, 'orchestration_code': 0,
                               'terminal_code_is_not_scientific_verdict': True})
        print('Dense terminal verified; preserve actual outcome, no retry. Independent FIFO may advance.',
              flush=True)
        return 0

if __name__ == '__main__':
    raise SystemExit(main())
