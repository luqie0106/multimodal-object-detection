"""Confirm post hoc roster/three cached arms; no inference, no ground truth exports."""
from pathlib import Path
import gzip,hashlib,json,sys
D=Path(__file__).resolve().parent
p=Path.cwd()/'runs/research/c3r-20261214a/B.json'
def sha(x):return hashlib.sha256(x.read_bytes()).hexdigest()
assert sha(p)=='3a5e334c61ebf374c2dd00e3213503171b71564f71c5ac66ea538074ce12a34a'
orig=json.loads(p.read_bytes())['images']
im= ['id','file_name','width','height']
def image(x):return {a['id']: tuple(a[k] for k in im) for a in x}
rs=D/'b700-image-only.json'; a=json.loads(rs.read_bytes())
assert image(a['images'])==image(orig) and len(image(orig))==700
sites=('b700-independent96','b700-cross96')
def draw(p):
    r=D/p/'native-noGT.json.gz'; s=json.loads((D/p/'pre-label-seal.json').read_bytes())
    assert s['sha']==sha(r) and s['labels_read'] is False and s['rows']==96
    with gzip.open(r,'rt') as q:return s,json.load(q)
s,r=draw(sites[0]); t,u=draw(sites[1])
assert set(r)=={'T','S','O'} and set(u)=={'T','S','O','V','I'} and all(r[k]==u[k] for k in r)
assert all(set(v)==set(r['T']) for v in u.values()) and len(u['T'])==96
expect={'thermal':('0af38bb5fbc7bb524f8ec470e46ce504b915f02fcb5362d93311cb3fe2c0b01f','ad23fcbc83d9a6d60dc1982d1db56ec128da9621b8344cee8ef948f95ad7d551'),
        'visible':('8493be71f51a1c0a741f8f71ec151039227579379de7bcba047c0470d9320c3c','ffb4b9461a1dad746be8f0f9c8330ed7743a1ba5fba4f75c232cd281b3d4c64a')}
for w,(i,j) in expect.items():assert sha(D/w/'config.json')==i and sha(D/w/'preprocessor_config.json')==j
print(json.dumps(dict(outcome='R18_CUSTODY_CHECKED',images_exact_id_filename_width_height=700,roster_sha=sha(rs),
  original_seal=s,cross_seal=t,original_cached_native_rows_identical={k:sum(len(x) for x in v.values()) for k,v in r.items()},
  config_processor_sha=expect),separators=(',',':')),flush=True)
