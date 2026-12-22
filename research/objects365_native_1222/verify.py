"""Independent readback: authoritative shards, per-IoU outcome closures and mean AP algebra."""
from pathlib import Path
import sys,json,gzip,hashlib
from collections import Counter
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
p=Path(sys.argv[1]).resolve();s=json.loads((p/'before-labels.json').read_bytes());q=json.loads((p/'audit.json').read_bytes())
assert h(p/'before-labels.json')==q['blind_seal']
counts=Counter();images=0
if 'shards' in s:
    for key,v in s['shards'].items():
        f=p/'shards'/key;assert h(f)==v;r=json.loads(gzip.decompress(f.read_bytes()));assert set(r)=={'O','C'} and set(r['O'])==set(r['C']);images+=len(r['O'])
        for m,rows in r.items():
            counts[m]+=sum(map(len,rows.values()))
            if m=='O':counts['OR']+=sum(row[0] not in (8,9,11) for d in rows.values() for row in d)
    assert images==700
else:
    for key,v in s['b_shards'].items():
        f=p/'B'/(key+'.json.gz');assert h(f)==v
        r=json.loads(gzip.decompress(f.read_bytes()));assert set(r)=={'S','T'};images+=1
        for m,rows in r.items():counts[m]+=len(rows)
    assert images==s['B']
for arm,ct in counts.items():
    co=q['counts'][arm];ap=q['map'][arm];assert ct==co['raw_rows'] and len(ap['class_AP'])==12 and abs(sum(ap['class_AP'].values())/12-ap['mAP'])<1e-7
    assert all(n+fp==co['top100_rows'] for n,fp in zip(co['native_TP_at_t'],co['unmatched_top100_at_t']))
K=('O','C') if 'O' in counts else ('T','S')
for ti,(th,z) in enumerate(q['cohorts'].items()):
    for arm in K:
        for sub in ['strict_old_geometry_missing','old_class_missing_despite_geometry','old_already_covered','all']:
            val=z[sub][arm+'_only'];assert sum(val['class_counts'].values())==val['GT']
        assert z['all'][arm+'_only']['GT']+z['all']['both']['GT']==q['counts'][arm]['native_TP_at_t'][ti]
        assert sum(z[k][arm+'_only']['GT'] for k in ['strict_old_geometry_missing','old_class_missing_despite_geometry','old_already_covered'])==z['all'][arm+'_only']['GT']
print(json.dumps(dict(outcome='INDEPENDENT_AGGREGATE_AND_SHARD_READBACK_PASS',images=images,row_counts=counts,blind_manifest=h(p/'before-labels.json'),audit_sha=h(p/'audit.json'),checks=['all sealed shard bytes','packed raw-row counts','class AP mean identity','10-threshold TP/FP closure','disjoint old geometry/class/covered cohorts','per-class count closure']),indent=2))
