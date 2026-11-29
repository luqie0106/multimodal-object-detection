"""Read-only R15 queue/checkpoint telemetry summary; no CUDA or checkpoint loading."""
import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig')) if path.exists() else None


def summary(job_id):
    job = Path('runs/val/mmd-r15-jobs') / ('job-' + job_id)
    plan = read(job / 'plan.json')
    if plan is None: raise FileNotFoundError(job / 'plan.json')
    result = {'sampled_utc': datetime.now(timezone.utc).isoformat(), 'job_id': job_id,
              'status': read(job / 'status.json'), 'final_exit_code':
              int((job / 'exit_code.txt').read_text()) if (job / 'exit_code.txt').exists() else None, 'tasks': []}
    for task in plan['tasks']:
        stage = job / task['id']; run = Path('runs/rgbdt') / f'mmd-r15-{task["id"]}-{job_id}-queue'
        item = {'id': task['id'], 'status': read(stage / 'status.json'), 'run': str(run),
                'stage_pull_path': str(stage.resolve()), 'complete': read(run / 'complete.json')}
        progress = read(run / 'progress.json')
        if progress:
            item.update(completed_epochs=progress['completed_epochs'], global_step=progress['global_step'],
                        epoch_seconds=progress['epoch_seconds'][-3:],
                        peak_reserved_mib=progress['peak_reserved_mib'],
                        learning_rates=progress['learning_rates'], metrics=progress['metrics'])
        history = run / 'epochs.jsonl'
        if history.exists():
            lines = history.read_text(encoding='utf-8').splitlines()
            rows = []
            for line in lines:
                try: rows.append(json.loads(line))
                except json.JSONDecodeError: pass  # A current final line may still be being written.
            if rows:
                last = rows[-1]
                item.update(completed_epochs=last['epoch'], epoch_seconds=last['epoch_seconds'],
                            peak_reserved_mib=last['peak_reserved_mib'], native=last['native'], best=last['best'])
        metrics = run / 'metrics.csv'
        if metrics.exists():
            rows = []
            for path in sorted(run.glob('metrics*.csv')):
                with path.open(encoding='utf-8') as stream:
                    rows.extend(csv.DictReader(stream))
            native = [r for r in rows if r.get('val/ema_mAP_50_95')]
            by_epoch = {int(r['epoch']) + 1: {'epoch': int(r['epoch']) + 1,
                'map': float(r['val/ema_mAP_50_95']), 'ap50': float(r['val/ema_mAP_50']),
                'ap75': float(r['val/ema_mAP_75'])} for r in native}
            item['native_validation'] = [by_epoch[k] for k in sorted(by_epoch)]
        item['retained_checkpoints'] = [{'name': p.name, 'bytes': p.stat().st_size}
            for p in sorted(run.glob('*')) if p.suffix in ('.ckpt', '.pth')]
        result['tasks'].append(item)
    return result


if __name__ == '__main__':
    os.chdir(Path(__file__).resolve().parent)
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--job-id', required=True)
    args = parser.parse_args()
    print(json.dumps(summary(args.job_id), ensure_ascii=False, indent=2))
