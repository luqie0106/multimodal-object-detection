"""Seal small R43 evidence and execution failures without reading Test predictions."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys
import time
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import r15_score as P

BASE = Path('runs/incoming/r43-c4')
RUNS = Path('runs/research/mmd-r43')


def record(path):
    return dict(path=str(path), bytes=path.stat().st_size, sha256=P.sha(path),
                created_unix=path.stat().st_ctime, modified_unix=path.stat().st_mtime)


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    required = {'inventory-02': 0, 'receive-score-01': 0, 'checkpoint-01': 1,
                'checkpoint-audit-02': 0, 'analysis-01': 0, 'sources-01': 0,
                'inventory-01': 1}
    attempts = []
    for attempt, expected in required.items():
        folder = RUNS / attempt
        code = int((folder / 'logs/exit_code.txt').read_text())
        assert code == expected, (attempt, code)
        error_lines, warnings = [], Counter()
        for p in (folder / 'logs').glob('*.stderr.log'):
            for line in p.read_text(encoding='utf-8', errors='replace').splitlines():
                if re.search('Traceback|Error:|Exception:', line): error_lines.append(line)
                if 'Warning:' in line: warnings[line.split('Warning:', 1)[0].split(':')[-1] + 'Warning'] += 1
        attempts.append(dict(attempt=attempt, exit_code=code, errors=error_lines, warning_types=warnings,
            files=[record(p) for p in sorted(folder.glob('logs/*')) if p.is_file()],
            launch=record(folder/'launch.json')))
    admission = P.read(BASE/'admission.json')
    checkpoint = P.read(BASE/'checkpoint-audit.json')
    sources = P.read(BASE/'source-audit.json')
    for r in (admission, checkpoint, sources): assert r['exit_code'] == 0
    inventory = P.read(BASE/'inventory.json')
    for r in inventory['files']:
        p = BASE/r['local']
        assert p.stat().st_size == r['bytes'] and P.sha(p) == r['sha256']
    # Byte-only preservation receipt: do not parse or evaluate Test1000 outputs.
    preserve = {
        'mmd_r38_round8_production.json': 'f97c1937166a7f2deca61a4cc5fac49ca5140af184a48a7106c471c02d2ef5e7',
        'runs/ops/r38-round8-production/delivery-final/V26/results.zip': 'e00128f61723947800c9dd1de35ed682b7a637f6976410014a3552bba9f36adb',
        'runs/ops/r38-round8-production/delivery-final/V26/project_version.zip': '50473e8505b4e83729655856110a8b84f46ccfe826550863ad09fe25a2bda2f1'}
    preserved = []
    for path, digest in preserve.items():
        assert P.sha(path) == digest, path
        preserved.append(record(Path(path)))
    unified = P.read(RUNS/'receive-score-01/evaluation/report.json')
    analysis = P.read(RUNS/'analysis-01/evidence/report.json')
    assert analysis['exit_code'] == 0
    for name, result in analysis['results'].items():
        assert result['baseline_exact_images'] == 600
        assert P.sha(RUNS/'analysis-01/evidence'/f'{name}.json.gz') == result['prediction_sha256']
    assert analysis['results']['V16-C4']['unified_exact_images'] == 600
    # Saved arrays only: distinguish final coverage from a genuinely new baseline miss.
    folder = RUNS/'analysis-01/evidence'
    with np.load(folder/'aligned_gt.npz', allow_pickle=False) as z:
        raw, nms = z['q__C4'].copy(), z['q__C4_nms'].copy()
    derived = {}
    with np.load(folder/'stages.npz', allow_pickle=False) as z:
        for name, result in analysis['results'].items():
            base, pool, final = (z[name+'__'+key] for key in ('baseline', 'input', 'final100'))
            novelty = {}
            for t in (.5, .75, .9, .95):
                novelty[str(t)] = {}
                for label, values in (('raw', raw), ('nms', nms)):
                    selected = (pool<t)&(values>=t)
                    novelty[str(t)][label] = dict(opportunities=int(selected.sum()),
                        baseline_already=int((selected&(base>=t)).sum()),
                        final_retained=int((selected&(final>=t)).sum()),
                        newly_covered_vs_baseline=int((selected&(base<t)&(final>=t)).sum()),
                        previously_covered_lost=int((selected&(base>=t)&(final<t)).sum()))
            a, b = result['metrics']['per_class'], result['baseline_metrics']['per_class']
            class_delta = {c: 100*(a[c]['AP50-95']-b[c]['AP50-95']) for c in a}
            without_rare = {c: sum(v for k,v in class_delta.items() if k!=c)/(len(a)-1)
                            for c in ('ball','light','garbage can','uav','tricycle')}
            top20 = {t: {k: after.get(k,0)-result['baseline_errors'][t]['top20'].get(k,0)
                         for k in set(after)|set(result['baseline_errors'][t]['top20'])}
                     for t, bands in result['errors'].items() for after in [bands['top20']]}
            derived[name] = dict(novelty=novelty, class_delta_pp=class_delta,
                leave_one_named_rare_class_out_delta_pp=without_rare,
                top20_error_delta=top20,
                fold_net={fold:{t:d['gained']-d['lost'] for t,d in v['transitions'].items()}
                          for fold,v in result['slices']['fold'].items()})
    P.write(out/'derived.json', dict(cases=derived,
        method='Saved stage/GT arrays and saved class AP only; no new fusion, IoU or AP computation',
        limitation='Final newly covered GT is not a causal attribution to an original C4 box', exit_code=0))
    P.write(out/'admission.json', dict(**admission, checkpoint_audit=checkpoint, source_audit=sources,
        native_score=P.read(BASE/'endpoint/native-score.json'), transfer_inventory=inventory))
    P.write(out/'unified.json', {k: v for k, v in unified.items() if k != 'input_report'})
    P.write(out/'analysis.json', analysis)
    P.write(out/'receipt.json', dict(attempts=attempts, preserved=preserved, transfer_records=36,
        checkpoint_transfer_count=1, checkpoint_audit_retry_reused_verified_file=True,
        failure_notes={
            'inventory-01': 'Server noninteractive PATH lacked python3; fixed absolute existing Python path. No artifact transfer or scientific computation occurred.',
            'checkpoint-01': 'Transfer succeeded and SHA passed; overstrict all-finite audit rejected native decoder.anchors +inf. Corrected audit checks exact complement of decoder.valid_mask and original source; reused complete checkpoint, no retransmission.'},
        route='All candidates/checkpoints AutoDL -> Windows direct; only small reports/log receipts copied to Mac',
        clocks=admission['complete']['telemetry'],
        source_sha256={str(p): P.sha(p) for p in sorted(Path('research/r43').glob('*')) if p.is_file()},
        scientific_runs='Unified scoring once; fixed analysis once; no detector forward/training/head fit',
        completed_unix=time.time(), exit_code=0))
    P.write(out/'manifest.json', {p.name: record(p) for p in sorted(out.glob('*.json'))})
    print(out/'receipt.json', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', required=True, type=Path)
    main(ap.parse_args().output)
