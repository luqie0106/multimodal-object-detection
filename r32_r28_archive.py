"""On Windows, seal original Best and collect only small R28 closeout evidence, CPU only."""
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent
NAME = 'mmd-r28-x-1024-cpu3'
RUN = ROOT / 'runs/rgbdt' / NAME
JOB = ROOT / 'runs/ops/r28-jobs' / NAME
MANAGED = JOB / 'managed'
ARCHIVE = ROOT / 'runs/ops/r32-archive' / NAME


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def digest(path):
    with path.open('rb') as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
        return h.hexdigest()


def audit():
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[k] = '2'
    import torch
    torch.set_num_threads(2)
    report = read(MANAGED / 'best/report.json')
    inspection = read(RUN / 'complete.json')
    src = RUN / 'best.pth'
    sha = digest(src)
    if (sha != report['checkpoint_sha256'] or inspection['completed_epochs'] != 100
            or inspection['best']['epoch'] != report['checkpoint_epoch']):
        raise ValueError('Best bytes/epoch not the completed, exported checkpoint')
    ck = torch.load(src, map_location='cpu', mmap=True, weights_only=False)
    epoch = int(ck['last_epoch']) + 1
    if epoch != report['checkpoint_epoch'] or ck['r15_identity'] != report['identity']:
        raise ValueError('Best payload identity mismatch')
    model, ema = ck.get('model', {}), ck.get('ema', {})
    ema_model = ema.get('module', {})
    states = ck.get('optimizer', {}).get('state', {})
    steps = [float(v['step']) for v in states.values() if 'step' in v]
    sched, scaler, rng = ck.get('lr_scheduler', {}), ck.get('scaler', {}), ck.get('rng', {})
    different = next((k for k, t in model.items() if k in ema_model and t.is_floating_point()
                      and not torch.equal(t, ema_model[k])), None)
    rng_lengths = {k: v.numel() if torch.is_tensor(v) else len(v) for k, v in rng.items()}
    cuda_rng = [t.numel() for t in rng.get('cuda', [])]
    recipe = ck['r15_identity']['recipe']
    iters = recipe['training_images'] // recipe['batch_size']
    updates = epoch * (-(-iters // recipe['accumulate']))
    checks = {
        'separate_live_and_ema': bool(different and model.keys() == ema_model.keys()),
        'adamw_moments_steps_groups': bool(states and len(steps) == len(states) and min(steps) > 0
            and ck['optimizer'].get('param_groups') and all('exp_avg' in v and 'exp_avg_sq' in v for v in states.values())),
        'scheduler_at_best_epoch': bool(sched.get('last_iter') == epoch * iters - 1 and sched.get('spec')),
        'gradscaler': bool({'scale', 'growth_factor', 'backoff_factor', 'growth_interval', '_growth_tracker'} <= scaler.keys()
                           and float(scaler['scale']) > 0),
        'ema_count': ema.get('updates') == updates,
        'rng': bool(set(rng) == {'python', 'numpy', 'torch', 'cuda'} and all(rng_lengths.values())
                    and cuda_rng and min(cuda_rng) > 0),
    }
    # R15 writes best.pth atomically. Independently retain the same bytes at a content-addressed path.
    retained = ARCHIVE / f'best-epoch{epoch:03}-{sha}.pth'
    if not retained.exists():
        os.link(src, retained)
    if not retained.samefile(src):
        raise ValueError('Retained path is not original NTFS file')
    # Windows read-only is shared by the hard links; only set it AFTER managed exit 0.
    if os.name == 'nt':
        import stat
        retained.chmod(stat.S_IREAD)
        if not retained.stat().st_file_attributes & stat.FILE_ATTRIBUTE_READONLY:
            raise RuntimeError('Could not protect retained best checkpoint')
    if torch.cuda.is_initialized():
        raise RuntimeError('CPU audit initialized CUDA')
    return {'utc': dt.datetime.now(dt.timezone.utc).isoformat(), 'epoch': epoch, 'best': ck['r15_best'],
            'bytes': src.stat().st_size, 'sha256': sha, 'source': str(src), 'retained_hardlink': str(retained),
            'windows_readonly': os.name == 'nt',
            'complete_training_state': all(checks.values()), 'checks': checks, 'keys': list(ck),
            'live_keys': len(model), 'ema_keys': len(ema_model), 'different_tensor': different,
            'optimizer_states': len(states), 'min_max_steps': [min(steps), max(steps)] if steps else None,
            'group_lrs': [g['lr'] for g in ck.get('optimizer', {}).get('param_groups', [])],
            'scheduler': sched, 'scaler': scaler, 'ema_updates': ema.get('updates'), 'rng_lengths': rng_lengths,
            'cuda_rng_bytes': cuda_rng, 'cuda_initialized': False, 'resumed_training': False}


def main():
    os.chdir(ROOT)
    attempt = Path((MANAGED / 'current_attempt.txt').read_text(encoding='utf-8-sig').strip())
    if (int((attempt / 'exit_code.txt').read_text().strip()) != 0 or read(MANAGED / 'complete.json')['exit_code'] != 0
            or attempt.parent.resolve() != MANAGED.resolve()):
        raise ValueError('R28 is not successfully completed')
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    out = ARCHIVE / 'evidence.zip'
    if out.exists():
        raise FileExistsError(out)
    proof = audit()
    sources = {'best-state.json': json.dumps(proof, indent=2).encode()}

    def include(key, path):
        if path.stat().st_size > 2_000_000:
            raise ValueError(f'Unexpected evidence size: {path}')
        sources[key] = path.read_bytes()

    for name in ('complete.json', 'epochs.jsonl', 'provenance.json', 'effective_config.yml'):
        include('train/' + name, RUN / name)
    for name in ('complete.json', 'current_attempt.txt'):
        include('managed/' + name, MANAGED / name)
    include('managed/exit_code.txt', attempt / 'exit_code.txt')
    include('managed/state.json', JOB / 'managed-state/state.json')
    for tag in ('final', 'best'):
        for name in ('report.json', 'native-score.json'):
            include(tag + '/' + name, MANAGED / tag / name)
        include(tag + '/scores.json', MANAGED / (tag + '-score-output') / 'scores.json')
        score = read(MANAGED / (tag + '-score-output') / 'report.json')
        sources[tag + '/validation.json'] = json.dumps({k: score[k] for k in ('validation', 'exit_code', 'preview', 'selection_bias')}, indent=2).encode()
    for stage in ['train'] + [f'{k}-{s}' for k in ('final', 'best') for s in ('collect', 'native_score', 'score')]:
        marker = MANAGED / stage / 'completed.json'
        info = read(marker)
        if info['exit_code'] or not info['cleanup_ok']:
            raise ValueError(stage)
        include('stages/' + stage + '.json', marker)
        log = Path(info['log'])
        for file in ['exit_code.txt', 'process.json'] + (['restore-best.json'] if stage == 'best-collect' else []):
            include('stages/' + stage + '/' + file, log / file)
    sources['SHA256SUMS.txt'] = ''.join(f'{hashlib.sha256(v).hexdigest()}  {k}\n' for k, v in sources.items()).encode()
    tmp = out.with_suffix('.tmp')
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as z:
        for k, v in sources.items():
            z.writestr(k, v)
    tmp.rename(out)
    print(json.dumps({'zip': str(out), 'bytes': out.stat().st_size, 'sha256': digest(out),
                      'complete_best_training_state': proof['complete_training_state']}))


if __name__ == '__main__':
    main()
