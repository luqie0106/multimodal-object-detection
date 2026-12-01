"""Focused contracts for the actual R27 action labels, query shuffle and native shape."""
import numpy as np
import torch
import r27_astra_research as R

torch.set_num_threads(2)
meta=R.read(R.OUT/'metadata.json')
data=dict(np.load(R.OUT/'prepared.npz'))
assert np.isfinite(data['G']).all() and np.isfinite(data['native']).all()
qm=meta['query_metadata']; qfold=np.array([x[5] for x in qm]); audit=[]
for f in range(5):
    for part,ids in enumerate([np.flatnonzero(qfold!=f),np.flatnonzero(qfold==f)]):
        p,n=R.donors(qm,ids,27000+2*f+part)
        assert all(qm[i][2]==qm[p[i]][2] and qm[i][4]!=qm[p[i]][4] for i in ids)
        assert set(p[ids]).issubset(set(ids))
        audit.append(dict(fold=f,partition=part,queries=len(ids),fallback=n,unique_donors=len(set(p[ids]))))
assert np.array_equal(R.utility([.49,.5,.75,.95,1]),[0,.1,.6,1,1])
du=R.utility(data['oq'])-R.utility(data['aq'])[:,None]
np.testing.assert_allclose(data['target'],np.maximum(du,0)-2*np.maximum(-du,0),atol=1e-7)
N=R.aggregate_native(data)
assert np.isfinite(N).all()
# Each query is one row; all repeated occurrences reference the same native source row.
keys=[tuple(x[:2]) for x in qm]
assert len(keys)==len(set(keys))
assert all(len(set(data['imfold'][np.array([q[0] for q in qm if q[4]==scene])]))==1 for scene in set(q[4] for q in qm))
R.jsave(R.OUT/'contracts.json',dict(passed=True,checks=['finite_features','risk_target_exact','same_query_identity','scene_folds','partition_class_cross_scene_shuffle'],shuffle=audit,exit_code=0))
print('R27 focused contracts passed')
