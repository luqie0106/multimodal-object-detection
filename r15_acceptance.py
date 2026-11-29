"""CPU verification of completed R15 native and unified scoring evidence."""
import argparse
import csv
import json
from pathlib import Path
from r11_deim import write_json
from r4b_collect_candidates import digest


def history_row(run, epoch):
    matches = []
    for path in sorted(run.glob('metrics*.csv')):
        with path.open(encoding='utf-8') as stream:
            for row in csv.DictReader(stream):
                if row.get('epoch') == str(epoch - 1) and row.get('val/ema_mAP_50_95'):
                    matches.append((path, row))
    if not matches: raise ValueError('Native validation row missing from current and pre-resume history')
    keys = ('val/ema_mAP_50_95', 'val/ema_mAP_50', 'val/ema_mAP_75')
    if len({tuple(float(row[k]) for k in keys) for _, row in matches}) != 1:
        raise ValueError('Conflicting native validation rows in resume history')
    return matches[-1]


def verify(folder):
    report = json.loads((folder / 'report.json').read_bytes())
    score = json.loads((folder.parent / (folder.name + '-score') / 'report.json').read_bytes())
    if score['candidate_sha256'] != report['candidate_sha256'] or score['checkpoint_sha256'] != report['checkpoint_sha256']:
        raise ValueError('Raw/unified score identities differ')
    result = {'candidate_sha256': report['candidate_sha256'], 'checkpoint_sha256': report['checkpoint_sha256'],
              'competition': {k: v['metrics'] for k, v in score['results'].items()},
              'checkpoint_selection_bias': report['checkpoint_selection_bias'],
              'h600_training_overlap': report.get('h600_training_overlap', False)}
    if report['candidate_family'] == 'rf':
        native = json.loads((folder / 'native-score.json').read_bytes())
        if not native['full_post']['passed'] or not native['converted']['passed']:
            raise ValueError('Native scorer parity failed')
        metrics = native['full_post']['native']
        run = Path(report['checkpoint_path']).parent
        history, row = history_row(run, report['checkpoint_epoch'])
        delta = {k: metrics[k] - float(row[v]) for k, v in
                 [('map', 'val/ema_mAP_50_95'), ('map_50', 'val/ema_mAP_50'), ('map_75', 'val/ema_mAP_75')]}
        result['native'] = native
        result['historical_native'] = {'metrics_csv_path': str(history), 'metrics_csv_sha256': digest(history), 'delta': delta,
                                       'passed': all(abs(v) < 1e-6 for v in delta.values())}
        write_json(folder / 'acceptance.json', result)
        if not result['historical_native']['passed']:
            raise ValueError('Export native metrics do not reproduce training validation')
    else:
        write_json(folder / 'acceptance.json', result)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--folder', type=Path, required=True)
    verify(p.parse_args().folder)
