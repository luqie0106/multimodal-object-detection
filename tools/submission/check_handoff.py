"""Check submission handoff using Git-tracked reports and standard library only."""
from pathlib import Path
import csv
import hashlib
import json
import math
import sys

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / 'docs/submission-handoff'
FIXED = ROOT / 'docs/evidence/final250-20261223/fixed-cpu'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(value, what):
    if not value:
        raise ValueError(what)


def verify():
    sources = read(DOC / 'copied-sources.json')
    seen = set()
    for item in sources:
        path = (ROOT / item['path']).resolve(strict=True)
        require(path.is_relative_to(ROOT) and path not in seen, 'unexpected or duplicate source')
        seen.add(path)
        require(digest(path) == item['sha256'], item['path'])
    custody = read(FIXED / 'custody.json')
    for name in ('initial-result.json', 'initial-before-labels.json', 'input-seal.json', 'independent-review.json'):
        require(digest(FIXED / name) == custody['hashes'][name], name)
    review = read(FIXED / 'independent-review.json')
    for name in ('stage.py', 'donor.py', 'score.py', 'run-fixed-cpu.sh'):
        actual = digest(ROOT / 'tools/submission/fixed250_cpu' / name)
        require(actual == custody['hashes'][name], name)
        if name in review['source_sha256']:
            require(actual == review['source_sha256'][name], name)
    r, b = read(FIXED / 'initial-result.json'), read(FIXED / 'initial-before-labels.json')
    require(r['binding'] == digest(FIXED / 'initial-before-labels.json') and b['labels_read'] is False, 'prediction custody')
    arms = {k: v['full_pct'][0] for k, v in r['arms'].items()}
    require(set(arms) == {'REF', 'Z', 'T', 'C', 'CT'} and all(math.isfinite(x) for x in arms.values()), 'fixed-arm set')
    require(arms['REF'] > arms['Z'] > arms['T'] > arms['C'] > arms['CT'], 'fixed S0 ordering')
    require(all(r[k] is False for k in ('gpu', 'sam', 'test1000', 'production')), 'unexpected phase')
    with (DOC / 'package-receipts.tsv').open(encoding='utf-8') as f:
        packages = {row['id']: row for row in csv.DictReader(f, delimiter='\t')}
    require(packages['250']['display_score_percent'] == '61.9' and len(packages['250']['zip_sha256']) == 64,
            'owner-reported online receipt')
    print(f'PASS: {len(sources)} copied-source hashes, fixed CPU custody and 4 code hashes')
    print('Online #250 (owner-reported): 61.9%; offline H600 S0: ' +
          ', '.join(f'{k} {v:.5f}%' for k, v in arms.items()))


if __name__ == '__main__':
    try:
        verify()
    except (OSError, ValueError, KeyError) as exc:
        sys.exit(f'Handoff validation failed: {exc}')
