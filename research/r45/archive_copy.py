"""Copy a fixed reviewed list at low priority; never delete or replace any file."""
import argparse
import hashlib
import json
import mmap
import os
from pathlib import Path
import subprocess
import time
from statistics import median

ROOT = Path('/home/luqie/projects/mmd')
ARCHIVE_UUID = '8E401E29401E1913'
FILES = (
    'runs/rgbdt/mmd-r8-yolo26-20261126-171604-smoke/weights/last.pt',
    'runs/rgbdt/mmd-r8-e1-R0-full-20261126-165058-smoke/weights/last.pt',
    'runs/rgbdt/mmd-r8-e1-B2Long-full-20261126-165903-smoke/weights/last.pt',
    'runs/rgbdt/mmd-r7-r1-full-20261125-222128-smoke/weights/last.pt',
)
ARCHIVE_SUBDIR = Path('MMD-archive/20261206-storage-01')
RATE = 2 << 20
TRAIN_RUN = Path('/mnt/mmdtraining/r45-large-1616-01')


class PauseArchive(RuntimeError):
    """Stop archive I/O without touching training or deleting partial evidence."""


def training_sample():
    service = subprocess.check_output(['systemctl', 'show', 'mmd-r45-nvme.service',
        '-p', 'ActiveState', '--value'], text=True).strip()
    if service != 'active':
        raise PauseArchive('Formal NVMe training is not active')
    updates = TRAIN_RUN / 'formal/updates.jsonl'
    with updates.open('rb') as stream:
        stream.seek(max(0, updates.stat().st_size - (256 << 10)))
        lines = stream.read().split(b'\n')
    # A seek can land inside the first JSON record; discard that record.
    # The final record can still be in flight while training appends it.
    rows = [json.loads(line) for line in lines[1:-1] if line]
    rows = [row for row in rows if row['step'] > 1617]
    if len(rows) < 8:
        raise PauseArchive('Need at least eight steady formal updates before archiving')
    if time.time() - updates.stat().st_mtime > 120:
        raise PauseArchive('Training has not reported an update for 120 seconds')
    gpu = float(subprocess.check_output(['nvidia-smi', '--query-gpu=utilization.gpu',
        '--format=csv,noheader,nounits'], text=True, timeout=10).strip().splitlines()[0])
    return rows[-8:], gpu


def io_guard(state):
    now = time.monotonic()
    if now < state.get('next_check', 0):
        return
    rows, gpu = training_sample()
    latest = rows[-1]['step']
    recent = median(row['seconds_since_previous_update'] for row in rows[-3:])
    baseline = state['baseline_update_seconds']
    if recent > baseline * 1.25:
        raise PauseArchive('Recent update time increased >25%; pause archive until reviewed')
    if time.time() - (TRAIN_RUN / 'formal/updates.jsonl').stat().st_mtime > max(60, baseline * 2):
        raise PauseArchive('Training update is delayed; yield all archive I/O')
    state['low_gpu_samples'] = state.get('low_gpu_samples', 0) + 1 if gpu < 60 else 0
    if state['low_gpu_samples'] >= 3:
        raise PauseArchive('GPU utilization below 60% in three samples; yield archive I/O')
    # Yield before either native save or validation and do not auto-retry.
    if (latest + 1) % 175 == 0 or (latest + 1) % 437 == 0:
        raise PauseArchive('Checkpoint/validation boundary approaching; yield archive I/O')
    if any((TRAIN_RUN / 'formal/native/checkpoints').glob('*.tmp')):
        raise PauseArchive('Checkpoint temporary file present; yield archive I/O')
    state.update(next_check=now+5, last_step=latest, last_gpu_util=gpu,
                 recent_update_seconds=recent)


def direct_verify(path, state):
    """Throttled aligned verification bypassing the destination page cache."""
    h = hashlib.sha256()
    size = path.stat().st_size
    total = 0
    fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
    try:
        with mmap.mmap(-1, 1 << 20) as memory:
            view = memoryview(memory)
            try:
                while total < size:
                    io_guard(state)
                    started = time.monotonic()
                    n = os.readv(fd, [view])
                    assert n > 0, 'Short archive direct read'
                    h.update(view[:n]); total += n
                    time.sleep(max(0, n/RATE - (time.monotonic()-started)))
            finally:
                view.release()
    finally:
        os.close(fd)
    assert total == size
    return h.hexdigest()


def transfer(source, state, destination=None):
    h = hashlib.sha256()
    f = destination.open('xb', buffering=0) if destination else None
    try:
        with source.open('rb', buffering=0) as stream:
            while True:
                io_guard(state)
                start = time.monotonic()
                data = stream.read(1 << 20)
                if not data:
                    break
                h.update(data)
                if f:
                    assert f.write(data) == len(data)
                # Read+write copying counts both directions against the cap.
                cost = len(data) * (2 if f else 1)
                time.sleep(max(0, cost/RATE - (time.monotonic()-start)))
        if f:
            os.fsync(f.fileno())
    finally:
        if f:
            f.close()
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    os.nice(19)
    subprocess.run(['ionice', '-c', '3', '-p', str(os.getpid())], check=True)
    rows, gpu = training_sample()
    durations = [row['seconds_since_previous_update'] for row in rows]
    baseline = median(durations)
    assert baseline > 0 and max(durations) <= baseline * 1.25, 'Formal training not yet steady'
    assert gpu >= 60, 'GPU not busy enough to establish training baseline'
    state = {'baseline_update_seconds': baseline, 'initial_step': rows[-1]['step']}
    a.out.mkdir(parents=True, exist_ok=False)
    mounts = json.loads(subprocess.check_output(['findmnt', '--json', '-S', 'UUID='+ARCHIVE_UUID], text=True))['filesystems']
    assert len(mounts) == 1 and 'rw' in mounts[0]['options'].split(',')
    mount = Path(mounts[0]['target'])
    archive = mount / ARCHIVE_SUBDIR
    archive.mkdir(parents=True, exist_ok=False)
    report = {'passed': False, 'source_root': str(ROOT), 'archive_uuid': ARCHIVE_UUID,
              'copy_root': str(archive),
              'archive_relative_root': str(ARCHIVE_SUBDIR),
              'rate_bytes_per_second': RATE, 'nice': 19, 'ionice': 'idle',
              'pause_policy': 'stop archive on >25% update slowdown, delayed updates, low GPU, or save/validation boundary; no automatic retry',
              'training_baseline_update_seconds': baseline,
              'source_deletions': False, 'files': [],
              'planned_files': [{'source': str(ROOT/r), 'archive': str(archive/r),
                                 'bytes': (ROOT/r).stat().st_size} for r in FILES]}
    try:
        for relative in FILES:
            io_guard(state)
            src = ROOT / relative
            assert not src.is_symlink() and src.resolve() == src
            st = src.stat()
            expected = transfer(src, state)
            dst = archive / relative
            dst.parent.mkdir(parents=True, exist_ok=True)
            report['in_progress'] = {'source': str(src), 'archive': str(dst),
                                     'bytes': st.st_size, 'source_sha256': expected,
                                     'status': 'copying; not yet verified'}
            (a.out/'manifest.json').write_text(json.dumps(report,indent=2))
            copied = transfer(src, state, dst)
            report['in_progress']['status'] = 'copy complete; verifying buffered and direct reads'
            verified = transfer(dst, state)
            direct = direct_verify(dst, state)
            now = src.stat()
            row = {'source': str(src), 'archive': str(dst),
                   'archive_uuid': ARCHIVE_UUID,
                   'archive_relative': str(ARCHIVE_SUBDIR/relative),
                   'bytes': st.st_size, 'sha256': expected,
                   'copy_sha256': copied, 'archive_sha256': verified, 'archive_direct_sha256': direct,
                   'source_identity_unchanged': (st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns) ==
                       (now.st_dev,now.st_ino,now.st_size,now.st_mtime_ns,now.st_ctime_ns),
                   'copy_verified': expected == copied == verified == direct and dst.stat().st_size == st.st_size,
                   'potential_reclaim_bytes_after_separate_authorization': st.st_size,
                   'category': 'two-epoch smoke checkpoint; not a production parent',
                   'source_retained': True}
            report['files'].append(row)
            report.pop('in_progress', None)
            (a.out/'manifest.json').write_text(json.dumps(report,indent=2))
            print(json.dumps(row), flush=True)
            assert row['copy_verified'] and row['source_identity_unchanged']
        report['passed'] = True
        report['total_bytes'] = sum(r['bytes'] for r in report['files'])
    except PauseArchive as exc:
        report.update(paused=True, pause_reason=str(exc), needs_manual_resume=True)
        print('Archive paused: '+str(exc), flush=True)
    except BaseException as exc:
        report['error'] = str(exc)
        raise
    finally:
        report['finished_at'] = time.time()
        report['training_observation'] = state
        report['verified_bytes'] = sum(r['bytes'] for r in report['files'] if r['copy_verified'])
        report['pending_sources'] = [str(ROOT/r) for r in FILES
                                    if not any(f['source'] == str(ROOT/r) and f['copy_verified'] for f in report['files'])]
        report['potential_reclaim_bytes_after_separate_authorization'] = report['verified_bytes']
        report['actual_reclaimed_bytes'] = 0
        (a.out/'manifest.json').write_text(json.dumps(report,indent=2))
        (archive/'copy-manifest.json').write_text(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
