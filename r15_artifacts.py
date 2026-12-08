"""Small R15 admission/delivery manifest writer; no training or scoring."""
import argparse
import json
import os
from pathlib import Path
import shutil
from r4b_collect_candidates import digest
from r11_deim import write_json


def admit(a):
    cfg = json.loads(a.config.read_bytes())
    run = Path('runs/rgbdt') / a.name
    one = json.loads((a.output / 'epoch1.json').read_bytes())
    two = json.loads((run / 'inspection.json').read_bytes())
    if one['completed_epochs'] != 1 or two['completed_epochs'] != 2:
        raise ValueError('Smoke needs full epoch1 and restored epoch2')
    for key in ('optimizer_steps_max', 'ema_updates'):
        if two[key] <= one[key]: raise ValueError('Resume failed to advance: ' + key)
    if two['peak_reserved_mib'] > two['device_total_mib'] - 512:
        raise ValueError('Measured smoke has less than 512MiB allocator headroom')
    preview = a.output / 'preview'
    if cfg['schema'] == 'mmd-r15-deimv2-v1':
        probe = json.loads((a.output / 'memory-probe' / 'memory-probe.json').read_bytes())
        if not probe.get('passed'):
            raise ValueError('Augmented memory probe did not pass')
    report = json.loads((preview / 'report.json').read_bytes())
    if report['images'] != 24 or digest(preview / 'candidates.json.gz') != report['candidate_sha256']:
        raise ValueError('Preview coverage/hash differs')
    if not (a.output / 'preview-score/score.json').exists() and not list((a.output / 'preview-score').glob('*.json')):
        raise ValueError('Unified preview score absent')
    write_json(a.output / 'admission.json', {'admitted': True, 'config_sha256': digest(a.config),
        'runtime_sha256': digest(a.runtime), 'config': cfg, 'smoke_run': a.name,
        'epoch1': one, 'epoch2': two, 'preview': report, 'evidence': str(a.output)})


def deliver(a):
    run = Path('runs/rgbdt') / a.name
    cfg = json.loads(a.config.read_bytes()); dest = a.output / 'checkpoints'; dest.mkdir(exist_ok=True)
    for source in run.iterdir():
        if source.is_file() and source.suffix in ('.ckpt', '.pth', '.pt'):
            target = dest / source.name
            if not target.exists(): os.link(source, target)
    # Closed-run files are linked only after training finishes. Checkpoints never copied in bulk.
    for name in ('config.json', 'effective_config.yml', 'metrics.csv', 'epochs.jsonl', 'progress.json', 'log.txt', 'complete.json', 'inspection.json', 'provenance.json'):
        source = run / name
        if source.exists():
            target = a.output / name
            if not target.exists(): os.link(source, target)
    for source in run.glob('metrics.before-resume-*.csv'):
        target = a.output / source.name
        if not target.exists(): os.link(source, target)
    job = a.output.parent
    evidence = a.output / 'evidence'; evidence.mkdir(exist_ok=True)
    for name in ('source', 'logs'):
        source = job / name
        if source.exists():
            target = evidence / name; target.mkdir(exist_ok=True)
            for path in source.rglob('*'):
                if not path.is_file(): continue
                if name == 'logs' and not path.relative_to(source).parts[0].startswith(cfg['id'] + '-'):
                    continue
                dest = target / path.relative_to(source); dest.parent.mkdir(parents=True, exist_ok=True)
                # Copy small logs: delivery's own active log can still grow.
                shutil.copy2(path, dest)
    for name in ('plan.json', 'launch.json', 'stages.json'):
        if (job / name).exists(): shutil.copy2(job / name, evidence / name)
    write_json(a.output / 'artifact_index.json', {'state': 'completed', 'config': cfg, 'run': str(run),
        'h600_training_overlap': cfg.get('training_images', 1400) == 2000,
        'files': {p.relative_to(a.output).as_posix(): {'sha256': digest(p), 'bytes': p.stat().st_size}
                  for p in a.output.rglob('*') if p.is_file() and p != a.output / 'artifact_index.json'
                  and not (p.parent == a.output and p.name in ('status.json', 'exit_code.txt'))},
        'pull_path': str(a.output.resolve())})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('mode', choices=('admit', 'deliver'))
    p.add_argument('--config', type=Path, required=True); p.add_argument('--name', required=True)
    p.add_argument('--output', type=Path, required=True); p.add_argument('--runtime', type=Path)
    a = p.parse_args(); globals()[a.mode](a)
