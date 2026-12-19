"""Original R16 tail code plus durable writer/reader/exit fixtures; no real data."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import gzip
import numpy as np

from fusion import Box, tail, SLOTS
from lineage_io import write_lineage, verify_lineage
from run import terminal_exit


def bad(fn,typ):
    try:fn()
    except typ:return
    raise AssertionError('invalid path incorrectly succeeded')


def main():
    # Use the real tail() transform with 100 original seats and an actual donor
    # that wins the final position. A true source identity may enter via NumPy's
    # arg-selection, but the original native ordinal is Python enumerate.
    a=[Box(1,((i%10+.5)/10,(i//10+.5)/10,.04,.04),.93) for i in range(99)]
    a.append(Box(1,(.98,.98,.02,.02),.002))
    d=Box(1,(.94,.94,.03,.03),.9)
    c=Counter()
    out,orig=tail(a,{12:[d],13:[],14:[]},c)
    assert c['total_accepted_new']==1 and (12,0) in orig and len(orig)==len(out)==100
    assert all(type(x) is int for x in sum((list(n) for n in orig),[]))
    with TemporaryDirectory() as tmp:
        p=Path(tmp)/'audit.gz'
        stems=['first','last']
        with write_lineage(p,stems,SLOTS) as emit:
            emit('first',orig);emit('last',orig)
        assert len(verify_lineage(p,stems,SLOTS))==64
        p=Path(tmp)/'failed.gz'
        def fail_after_one():
            with write_lineage(p,stems,SLOTS) as emit:
                emit('first',orig)
                changed=[(np.int64(0),n) if i==0 else (s,n) for i,(s,n) in enumerate(orig)]
                emit('last',changed)
        bad(fail_after_one,TypeError)
        assert not p.exists() and not list(Path(tmp).glob('*.part'))
        def missing():
            with write_lineage(p,stems,SLOTS) as emit:emit('first',orig)
        bad(missing,ValueError)
        assert not p.exists()
        # A complete gzip envelope is insufficient when it has fewer JSON rows.
        with gzip.open(p,'wb') as z:z.write(b'["first",[]]\n')
        bad(lambda:verify_lineage(p,stems,SLOTS),ValueError)
    assert terminal_exit(dict(outcome='ENGINEERING_STOP',exit_code=1,accounting_complete=True))==1
    assert terminal_exit(dict(outcome='COMPLETE',exit_code=0,accounting_complete=False))==1
    assert terminal_exit(dict(outcome='COMPLETE',exit_code=0,accounting_complete=True))==0
    print('PASS: real R16 tail, injected np.int64 and short gzip fail atomically, complete lineage and exit proofs')


if __name__=='__main__':main()
