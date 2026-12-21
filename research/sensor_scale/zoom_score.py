"""Evaluate each zoom as an independent detector. Reuse original E05 and paired scorer."""
from pathlib import Path
import sys, fcntl
import evaluate as A
from evaluate import S, ROOT, names

base=Path(__file__).resolve().parent
o=base/'local'

def prepare():
    import e05_competition_eval as E
    from r9_cpu.d2_rt_duplicates_lib import nms
    z=S.gz(base/'zoom.json.gz')
    out={}
    assert set(z)==set(names)
    for k in names:
        bank={}
        for s,r in z[k].items():
            b=[E.Box(int(c),tuple(v[:4]),v[4]) for c,*v in r]
            assert len(b)<=300 and all(E.valid_box(x) and x.confidence>=.001 for x in b)
            bank[s]=[[x.category,*x.xywh,x.confidence] for x in nms(b,.7)]
        assert len(bank)==600
        out[k]=S.emit(o/(k+'.json.gz'),bank)
        print(k,sum(map(len,bank.values())),out[k])
    S.emit(o/'native.json',out)

if __name__=='__main__':
    if sys.argv[1]=='native':
        o.mkdir()
        prepare()
    else:
        A.HERE=o
        with (ROOT/'runs/ops/cpu-sidecar-guard-20261217a/replay-heavy.lock').open('rb') as g:
            fcntl.flock(g,fcntl.LOCK_EX|fcntl.LOCK_NB)
            A.run(o/sys.argv[1])
