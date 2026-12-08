"""Windows integration acceptance of the fixed R15 scorer using existing RF evidence."""
import json
import os
from pathlib import Path
from r15_score import evaluate


def main():
    output = Path('runs/val/mmd-r15-score-acceptance')
    source = Path('runs/val/mmd-r12-rf-native/job-20261128-210723/result')
    export = output / 'reference-export'; export.mkdir(parents=True, exist_ok=False)
    report = json.loads((source / 'report.json').read_bytes())
    report['checkpoint_selection_bias'] = False
    (export / 'report.json').write_text(json.dumps(report), encoding='utf-8')
    os.link(source / 'candidates.json.gz', export / 'candidates.json.gz')
    result = evaluate(export, output / 'score', 'rf')
    # Replacing RF with the identical frozen RF checkpoint must preserve V09 exactly.
    results = result['results']
    if results['V09']['metrics'] != results['V09_replace_slot']['metrics']:
        raise ValueError('Identical RF slot replacement changed V09')
    print('R15 full H600 baseline/replacement acceptance passed')


if __name__ == '__main__': main()
