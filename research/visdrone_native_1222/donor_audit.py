from pathlib import Path
import json,hashlib,pickle
import numpy as np
P=Path.home()/'.local/share/mmd-q-ssd-20261221/dot-visdrone-native-1222/assets'
v=P/'ppyoloe_crn_s_80e_visdrone.pdparams';c=P/'ppyoloe_crn_s_300e_coco.pdparams'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(v)=='f5f314dfbafa8bdb46fc448254900c7f8c6011352309a48a3555affa26239a0d' and sha(c)=='9d1e461db53f6ae135f79bed1bb4c1d2ba2f86b4914ddef03f127e4ff650e5cb'
V=pickle.load(v.open('rb'),encoding='latin1');C=pickle.load(c.open('rb'),encoding='latin1');chk={}
for pre in ('backbone','neck','yolo_head'):
 a={k for k in V if k.startswith(pre+'.')};b={k for k in C if k.startswith(pre+'.')};both=a&b
 incompatible=[k for k in sorted(both) if V[k].shape!=C[k].shape];assert all(k.startswith('yolo_head.pred_cls.') for k in incompatible)
 same=sum(np.array_equal(V[k],C[k]) for k in both if k not in incompatible);chk[pre]=dict(V=len(a),C=len(b),matched_shapes=len(both)-len(incompatible),equal_values=same,changed_values=len(both)-len(incompatible)-same,mismatched_shapes=incompatible,extra_C=sorted(b-a),extra_V=sorted(a-b))
print(json.dumps(dict(VisDrone_sha=sha(v),COCO_sha=sha(c),Vis_labels=10,C_labels=80,shared=chk,meaning='Official VisDrone config initializes directly from COCO donor. Optional COCO fixed-resolution grids are regenerated and checked before use. Same topology except 10-vs-80 classifiers; treatment is full supervised adaptation + dataset + label vocabulary, not an isolated domain effect.'),indent=2))
