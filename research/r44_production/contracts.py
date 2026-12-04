"""Small numerical contracts for source budgets and head feature interfaces."""
import numpy as np
from e05_competition_eval import Box
from research.r44_production.fusion import make_pool,pool_features,rerank_pool
from research.r44.run import make_pool as original_pool


def checks():
    w=Box(0,(.2,.2,.1,.1),.5);c=Box(1,(.4,.4,.1,.1),.8);b=Box(2,(.7,.7,.2,.2),.6)
    rows,k=make_pool([w],[c],[b],32.5,4)
    old,oldk=original_pool([w],[c],[b],32.5)
    assert rows==old and np.array_equal(k,oldk)
    r2,k2=make_pool([w],[c],[b],32.5,2)
    assert next(x.confidence for x,t in zip(r2,k2) if t==2)==next(x.confidence for x,t in zip(rows,k) if t==2)/2
    assert next(x.confidence for x,t in zip(r2,k2) if t==1)==next(x.confidence for x,t in zip(rows,k) if t==1)
    dedup,kind=make_pool([w],[w],[w],32.5,4);assert dedup==[w] and kind.tolist()==[0]
    x32=pool_features(rows,[w],[w],k,'TransferExpanded');x35=pool_features(rows,[w],[w],k,'ExpandedContext')
    assert x32.shape==(3,32) and x35.shape==(3,35) and np.array_equal(x35[:,:32],x32)
    assert np.array_equal(x35[:,32:],np.eye(3,dtype='float32')[k]) and x35.dtype==np.float32
    class Head:
        n_features_in_=35
        def predict(self,x):assert np.array_equal(x,x35);return np.full(len(x),.5)
    out=rerank_pool(rows,[w],[w],k,Head(),'ExpandedContext');assert len(out)==3
    return dict(original_pool_exact=True,best_budget2_vs4=True,c4_budget_unchanged=True,
        class_coordinate_dedup=True,feature_order32_plus_kind3=True,n_features=35,dtype='float32',exit_code=0)
