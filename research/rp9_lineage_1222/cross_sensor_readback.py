"""Read sealed disjoint native streams, exact same A GT index. No synthesized ensemble or OR oracle AP."""
from pathlib import Path
import hashlib,json,numpy as np
H=Path.home();base=H/'.local/share/mmd-q-ssd-20261221';P1=H/'projects/mmd/runs/research/dot62-h2x-depth-ordinal-p1-20261221a/score';D=base/'dot-rp9-lineage-1222';Y=base/'dot-objects365-native-1222'
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p,d):
 assert h(p)==d
 with np.load(p,allow_pickle=False) as f:return f['stems'].tolist(),f['winners']>=0
meta=json.loads((P1/'complete.json').read_bytes());rp=json.loads((D/'score/result.json').read_bytes());o=json.loads((Y/'score/result.json').read_bytes());assert rp['iou']==o['iou'] and rp['classes']==o['classes']
union={}
for p in ('P2E2','P13E2'):
 af=f'{p}-E10.npz';s,a=load(P1/af,meta['pinned_asset_arrays'][af]);w={}
 for m,dir_,res in [('O',Y,o),('C',Y,o),('OR',Y,o),('RP',D,rp)]:
  f=f'{p}-{m}.npz';ss,ww=load(dir_/'score'/f,res['assets'][f]);assert ss==s and ww.shape==a.shape==(4028,10);w[m]=(ww&~a,~ww&a)
 union[p]={}
 for m in ('O','C','OR'):
  rg,rl=w['RP'];og,ol=w[m];union[p][m]={k:v.sum(0).tolist() for k,v in {'RP_only_gain':rg&~og,'other_only_gain':og&~rg,'both_gain':og&rg,'RP_only_loss':rl&~ol,'other_only_loss':ol&~rl,'both_loss':ol&rl}.items()}
out={'purpose':'Descriptive target-ID sets using three separate evaluated append policies; not a joint policy/AP, cannot add these gains as a yield prediction.','iou':rp['iou'],'relative_to':'modern 27-source A per pool','scores_sha':{'O365':h(Y/'score/result.json'),'RP9':h(D/'score/result.json')},'outcomes':union}
with (D/'score/cross-sensor-observation.json').open('x') as f:json.dump(out,f,indent=2)
