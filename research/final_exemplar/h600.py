"""Same blind detector, separate official held-out name manifest; never opens H600 labels."""
from ioex import *
from blind import main
import gzip
H=D/'h600';H.mkdir(exist_ok=True);(H/'native').mkdir(exist_ok=True)
scope=R/'mmd_r38_r39_v16.json';assert dig(scope)=='9a80707eaff8d22007a1c7c0338c7a54c408504f4eabde336ce18b680d0bf986'
r=json.loads(scope.read_text())['manifest'];manifest=R/r['path'];assert dig(manifest)==r['sha256']
stems=[Path(x.strip().replace('\\','/')).stem for x in manifest.read_text(encoding='utf-8-sig').splitlines() if x.strip()]
im={x.stem:x.name for x in (R/'datasets/Train2000/visible').iterdir()}
assert len(stems)==len(set(stems))==600 and all(s in im for s in stems)
names=H/'blind-images.json';put(names,[{'file':im[s]} for s in stems]);main(H,names,600)
z=json.loads((H/'sealed-before-labels.json').read_text());banks={a:{} for a in ('F','T','S')}
for s in stems:
 p=H/'native'/(s+'.json');assert dig(p)==z['shards'][p.name];q=json.loads(p.read_text())
 for a,bank in banks.items():
  bank[s]=[[int(c),(x1+x2)/2,(y1+y2)/2,x2-x1,y2-y1,v] for c,v,x1,y1,x2,y2 in q['arms'][a]]
a={}
for arm,bank in banks.items():
 p=H/(arm+'.json.gz');put(p,gzip.compress(json.dumps(bank,allow_nan=False,sort_keys=True,separators=(',',':')).encode(),mtime=0))
 a[arm]=dict(sha256=dig(p),rows=sum(map(len,bank.values())),nonempty=sum(map(bool,bank.values())))
put(H/'sealed.json',dict(labels_read=False,images=600,arms=a,source_native=dig(H/'sealed-before-labels.json'),names=dig(names),fit=dig(D/'fit.json')))
print('NATIVE READY',a,flush=True)
