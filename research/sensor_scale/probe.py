"""One identical ExtraTrees fit per information source. Predictions persist before labels."""
from points import HERE, np, time, size, resource, sys
from sklearn.ensemble import ExtraTreesRegressor

arms=['PR','PRM','PRMS','PRMD','PRMJ','PRMI','PRMID']
def matrix(a,k):
    return np.concatenate([a[t] for t in k],axis=1)

def fit():
    a=dict(np.load(HERE/'train.npz'))
    b=dict(np.load(HERE/'blind.npz'))
    assert len(a['wh'])==10389
    y=np.log(a['wh'])
    out={}
    for k in arms:
        model=ExtraTreesRegressor(n_estimators=80,min_samples_leaf=4,random_state=46,n_jobs=1)
        model.fit(matrix(a,k),y)
        out[k]=np.exp(model.predict(matrix(b,k)))/size
        print(k,round(time.process_time(),2))
    np.savez(HERE/'blind-pred.npz',**out)
    print('peakKiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

if __name__=='__main__':
    fit()
