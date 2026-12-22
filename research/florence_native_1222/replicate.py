"""Exactly the frozen blind reader, with a disjoint roster; reuse previous code, not weights/candidates modified."""
import sys
from pathlib import Path
import blind
D=blind.D
stems=lambda xs:{Path(x['file_name']).stem for x in xs}
all96=blind.roster(96);prev=blind.read(D/'before-labels-32.json')
assert set(str(a['id']) for a in all96[:32])==set(prev['B_shards'])
add=all96[32:];assert len(add)==64 and not stems(add)&stems(all96[:32])
# Keep original main path and safety assertions unchanged except replacing the roster and seal size.
p=Path(blind.__file__);assert blind.hashf(p)==prev['code_sha']
new=p.read_text().replace('assert size in (4,32)','assert size==64').replace('ims=roster(size)','ims=REPLICATION')
assert new.count('REPLICATION')==1
g={'__name__':'blind_replication','__file__':str(p),'REPLICATION':add};exec(compile(new,str(p),'exec'),g);sys.argv=[str(p),'64'];g['main']()
