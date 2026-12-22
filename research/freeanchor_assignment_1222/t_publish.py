"""Validate the sole independent CPU2 T arm, and publish without ever replacing or writing a canonical arm in progress."""
import ctypes,sys,os,json,gzip,hashlib,numpy as np
from pathlib import Path as P
D=P.home()/'.local/share/mmd-q-ssd-20261221/truncation-1222/freeanchor'; X=D/'isolated-T';s=X/'mature-T';dst=D/'mature-T'
h=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();z=json.loads((s/'complete.json').read_text());p=s/'before-labels.json';b=json.loads(p.read_text()); assert z['seal']==h(p) and z['official_12class'] and not z['gpu'] and b['inputs_blind'] and b['append_weight']==2
if (D/'mature-S').is_dir():raise RuntimeError('canonical S already started; reserve artifacts; no publication')
assert not dst.exists()
for k,cc in [('P2E2','2100a414d08200248ec9b4729560d95888b452b35d60f45e5eaeeb3592f9cef5'),('P13E2','1423133c99465cf625584b01b1697a1a32b86ecd3f6b70f3dc484519c93593d9')]:
 f=s/(k+'-noGT.json.gz');assert b['baseline'][k]==cc and b['parity'][k]==4 and h(f)==b['hashes'][k]
 pred=json.loads(gzip.decompress(f.read_bytes()))
 with np.load(s/(k+'-scores.npz'),allow_pickle=False) as a:assert len(pred)==600 and set(pred)==set(a['stems'].tolist()) and np.isfinite(a['ap']).all() and a['winners'].shape==(4028,10)
lib=ctypes.CDLL(None,use_errno=True);rc=lib.renameat2(-100,os.fsencode(s),-100,os.fsencode(dst),1);assert rc==0,ctypes.get_errno()
print('PUBLISHED complete verified T with RENAME_NOREPLACE',h(dst/'complete.json'))
