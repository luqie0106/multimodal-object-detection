"""Post-prefix, prespecified-before-full-readout scale check. No model or image forward."""
import ast,sys,json,hashlib,os
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import linear_sum_assignment,minimize
src=Path(__file__).with_name('assess.py')
mod=ast.parse(src.read_text());defs=[x for x in mod.body if isinstance(x,ast.FunctionDef) and x.name in ('fit','unit','digest','dumps')]
exec(compile(ast.Module(body=defs,type_ignores=[]),str(src),'exec'))
D=Path.home()/'.local/share/mmd-q-ssd-20261221/dot-region-semantics-1222'
for n in (48,96):
 dst=D/f'eval-{n}'
 if not (dst/'summary.json').exists():continue
 r=json.loads((dst/'summary.json').read_text())
 with np.load(dst/'held-target-evidence.npz') as ev:
    assert digest(dst/'held-target-evidence.npz')==r['output_sha256']['held-target-evidence']
    data={k:ev[k] for k in ev.files}
 valid=data['valid'];f=data['fold'];s=data['scene'];y=data['y']
 a=[];v=[];aid=[]
 for i in range(n):
    with np.load(D/'rows'/f'{i:03d}.npz') as z:
        if int(z['n']):
            a.extend(z['area']);v.extend(z['student']);aid.extend(z['aid'])
 assert np.array_equal(aid,data['aid']);a=np.asarray(a)
 x=unit(v)/np.sqrt(2);loss=np.full(len(y),np.nan);out=np.full(len(y),-1)
 for j in range(4):
    t=np.flatnonzero(valid&(f!=j));q=np.flatnonzero(valid&(f==j))
    tr=[]
    for c in range(12):
        ix=t[y[t]==c]
        if len(ix)<2:continue
        dist=np.abs(np.log(a[ix])[:,None]-np.log(a[ix])[None,:]);diff=s[ix,None]!=s[ix][None,:];u,b=linear_sum_assignment(dist+1e5*(~diff))
        tr.extend(ix[u[diff[u,b]]])
    tr=np.asarray(sorted(tr));w,r1=fit(x[tr],y[tr]);L=x[q]@w[:-1]+w[-1];lp=L-logsumexp(L,axis=1,keepdims=True)
    loss[q]=-lp[np.arange(len(q)),y[q]];out[q]=lp.argmax(1)
 def one(m):
    g=m&valid;T=data['loss_ST'];Tp=data['pred_ST'];n0=int(g.sum())
    return dict(n=n0,scenes=len(set(s[g])),NLL_null=float(loss[g].mean()),NLL_ST=float(T[g].mean()),null_minus_T=float((loss[g]-T[g]).mean()),
     corrected_vs_null=int((g&(out!=y)&(Tp==y)).sum()),damaged_vs_null=int((g&(out==y)&(Tp!=y)).sum()),accuracy_null=float((out[g]==y[g]).mean()))
 o={'notes':'Retrospective sensitivity after reading first 48, before final 96. Zero teacher at exactly same normalization and regularization as S/T. Gives no zero-vector accuracy gate.',
 'all':one(np.ones(len(y),bool)),'teacher_not_better':one(data['tiou']<=data['siou']),'no_match50':one(data['tiou']<.50)}
 dumps(dst/'equal-scale-null.json',o);print(json.dumps(o),flush=True)
