"""Previously computed 600 paired scene draws and completed historical fit metadata, no new evaluation."""
import json,statistics as st
from pathlib import Path
import numpy as np
D=Path.home()/'.local/share/mmd-q-ssd-20261221'
R=Path('runs/research')
x=Path('runs/ops/r18-jobs/r18-night-01/cascade-train')
a=list(map(json.loads,(x/'epochs.jsonl').read_text().splitlines()))
out={'cascade':dict(epochs=len(a),updates=a[-1]['updates'],lr=a[-1]['lr'],loss=[z['mean_loss'] for z in a],
       peak_mib=max(z['peak_reserved_mib'] for z in a),mean_fit_s=st.mean(z['train_seconds'] for z in a),
       mean_with_eval_s=st.mean(z['epoch_with_validation_seconds'] for z in a),
       exit_code=int((x.parent/'exit_code.txt').read_text()))}
for p in ('P2E2','P13E2'):
    def load(path):
        with np.load(path) as z:return z['stems'].tolist(),z['ap'][:601,0],z['per_class'].mean(1)
    s,b,cl=load(D/f'dot-null-slot-20261222/private/{p}-null-scores.npz')
    out[p]={}
    for k,path in dict(rp9=D/f'dot-rp9-lineage-1222/score/{p}-RP.npz',
        soloO=D/f'truncation-1222/solo/mature-O/{p}-scores.npz',
        m2f=R/f'dot62-mask2former-native-h600-20261221b/formal/score/{p}-M2F.npz',
        dla=R/f'astra-r7-hqa-dla-cpu-20261220a/dla-corrected-dual/{p}-native_S4-paired.npz').items():
        names,v,c=load(path);assert names==s and len(v)==601
        out[p][k]=dict(delta_pp=v[0]-b[0],paired_95_pp=None if k=="dla" else np.quantile((v-b)[1:],[.025,.975]).tolist(),class_delta=(c-cl).tolist())
print(json.dumps(out,indent=1))
