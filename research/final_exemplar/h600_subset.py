"""How much independently detected evidence is on *new* scenes? No scoring labels."""
from ioex import *
from collections import Counter
from importlib.util import spec_from_file_location,module_from_spec
import gzip
src=R/'runs/research/e4-independent-set-20261219a-r2/source/e4_assets.py';assert dig(src)=='4cef65d4c5d34270ddc2af7c3b1251e5fff5ec7bd0b4f004d265f78fb9f035ff';spec=spec_from_file_location('e4e',src);e=module_from_spec(spec);spec.loader.exec_module(e)
scope,st=e.canonical();groups,new=e.subgroup_inputs(scope,st);z=json.loads((D/'h600/sealed.json').read_bytes());q={'new_image_count':len(new),'new_unique_scenes':len({groups[s][0] for s in new}),'all_unique_scenes':len({x[0] for x in groups.values()}),'seal':dig(D/'h600/sealed.json'),'arms':{}}
for k,y in z['arms'].items():
 p=D/'h600'/(k+'.json.gz');assert dig(p)==y['sha256'];b=json.loads(gzip.decompress(p.read_bytes()));res={}
 for typ,sel in [('new145',new),('shared455',set(st)-new)]:
  rows=[r for s in sel for r in b[s]];res[typ]={'rows':len(rows),'active_images':sum(bool(b[s]) for s in sel),'active_scenes':len({groups[s][0] for s in sel if b[s]}),'category_counts':dict(Counter(str(r[0]) for r in rows))}
 q['arms'][k]=res
put(D/'h600/subset-custody.json',q);print(json.dumps(q),flush=True)
