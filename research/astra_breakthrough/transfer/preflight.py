"""Real input path only. No scoring, GPU or substitution for missing trained models."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import score as S
from score import O
f=S.load('F_A')
r=S.load('RF0')
p=S.paired(r,r)
with S.gzip.open(S.run/'z-roi-k-mature-20261216a/crops.jsonl.gz') as fh:
    kh=S.E.unpack({s:[b for _,_,_,b,t in rows if t=='kept'] for s,rows in map(S.json.loads,fh)})
assert len(kh)==563
v=S.filter_slot(f,kh)
for name in S.pools:
    O.switch(name)
    for stem in S.names[::50]:
        assert list(S.infer(stem,None,None))==O.refs[name][stem]
        assert len(S.infer(stem,v,p))<=100
    print(name,'12 real reproductions plus 12 interface checks',flush=True)
print('CPU_preflight_ok',S.resource.getrusage(S.resource.RUSAGE_SELF).ru_maxrss)
