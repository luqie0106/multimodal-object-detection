"""Independent frozen pre-check: first real shuffled batch containing an admissible same-class cross-identity match."""
import json,os
from inventory import transform,endpoints,unambiguous,matching
import corner as C
from pathlib import Path as P
import torch,random,numpy as np
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
torch.manual_seed(46);np.random.seed(46);random.seed(46)
ims,d=C.dataset();order=C.mkorder();cs=[]
for j in range(700):
 rr=[ims[k] for k in order[2*j:2*j+2]]
 p0=[]
 for im in rr:
  m=transform(im['width'],im['height']);r=unambiguous([(x['category_id'],endpoints(x['bbox'],m)) for x in sorted(d[im['id']],key=lambda a:a['id']) if not x['iscrowd']]);pp=matching(r)[0];p0.append(len(pp))
 if sum(p0):break
n=C.boot();ini,orig,b=C.init(n,'cpu');before=C.sig(b);a=C.train_step(n,b,ini,orig,rr,d,'cpu',True);after=C.sig(b)
assert before['S']==before['T'] and after['S']!=after['T'] and a['arms']['S']['stats']['swappable']==a['arms']['T']['stats']['swappable']>0
assert a['arms']['S']['loss']!=a['arms']['T']['loss'] and a['arms']['S']['grad_norm']>0 and a['arms']['T']['grad_norm']>0
print(json.dumps(dict(shuffled_batch_index=j,admissible_pairs_per_image=p0,real_result=a,shared_initial_tag_hash=before['S'],next_T_model_ema=after['T'],next_S_model_ema=after['S'])))
