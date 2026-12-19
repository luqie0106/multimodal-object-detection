"""Use actual sealed no-label query geometry and sparse synthetic NP witness, never score."""
from pathlib import Path
import json,sys,tempfile
import numpy as np
import dispatch
from edge import decode
from placebo import placebo
from study import sealed_extract

primary=Path.cwd()/'runs/research/clean1400-edge320-20261219a'
q=json.loads((primary/'H-query.json').read_text())
rng=np.random.default_rng(4321)
p=rng.uniform(-.08,.08,size=(len(q),4))
a,b,c=placebo(q,p)
assert np.array_equal(a!=0,b!=0)
assert all(decode(row,x)==decode(row,y) for row,x,y in zip(q,p,a))
assert c['permuted_edges']>1 and c['active_rows']<=778
assert np.array_equal(b,placebo(q,p)[1])
try:sealed_extract(Path.cwd(),primary,Path('/tmp/absent'));raise AssertionError('unlocked extract accepted')
except ValueError as e:assert 'isolated' in str(e)
with tempfile.TemporaryDirectory(prefix='mmd-edge320-contract-') as t:
    t=Path(t);des=t/'strips.npy'
    mm=np.lib.format.open_memmap(des,mode='w+',dtype=np.float16,shape=(7142,4,4608));mm.flush();del mm
    (t/'freeze.json').write_text('{}')
    (t/'feature.json').write_text(json.dumps(dict(exit_code=0,rows=7142,
      freeze_sha256=dispatch.sha(t/'freeze.json'),descriptor_sha256='a'*64)))
    original=dispatch.OUT
    try:
        dispatch.OUT=t
        assert dispatch.feature_valid()==dispatch.sha(t/'feature.json')
        with des.open('r+b') as f:f.truncate(des.stat().st_size-1)
        try:dispatch.feature_valid();raise AssertionError('truncated bank accepted')
        except ValueError:pass
    finally:dispatch.OUT=original
print(json.dumps(dict(actual_query_stems=len({r['stem'] for r in q}),exact_query_rows=len(q),
    synthetic_action_dose_control=c,no_H_truth_no_Test_no_GPU_no_scores=True,missing_GPU_lock_refused=True,
    actual_NPY_reader_caught_truncation=True)))
