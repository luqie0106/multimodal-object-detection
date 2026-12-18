import json
from pathlib import Path
import sys

p=Path(sys.argv[1]); split=sys.argv[2]
measured=[]
for f in sorted(p.rglob('cpu-*.time')):
    lines=f.read_text().strip().splitlines()
    assert lines
    u,s,w,r=map(float,lines[-1].split())
    measured.append(dict(relative_path=str(f.relative_to(p)),cpu_core_s=u+s,wall_s=w,max_rss_bytes=int(r*1024)))
witness=[]
for k in 'DER':
    assert (p/f'cpu-{k}.exit').read_text().strip()=='0'
    w=next(json.loads(x) for x in reversed((p/f'cpu-{k}.log').read_text().splitlines()) if x.startswith('{"split"'))
    assert w['success'] and w['cpu_real_frames']==1 and w['split']==split and w['family']==k
    witness.append(w)
actual=dict(cpu_core_seconds=sum(e['cpu_core_s'] for e in measured),wall_seconds=sum(e['wall_s'] for e in measured),
            peak_rss_bytes=max(e['max_rss_bytes'] for e in measured),gpu_s=0)
with (p/'cpu-smoke.json').open('x') as f:
    json.dump(dict(split=split,witness=witness,actual=actual,attempts=measured),f,indent=2)
    f.write('\n')
print(json.dumps(actual))
