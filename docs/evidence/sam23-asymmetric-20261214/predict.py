"""Frozen single mechanism. Only paired eligible edges vary. No AP fitting."""
import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def second(st):
    read = st.P.read
    path = st.HERE / 'oracle'
    assert (path / 'exit').read_text().strip() == '0'
    prior = {p: read(path / (p+'.json'))['arms'] for p in st.G.POOLS}
    channel = next((k for k, ctrl in [('M', 'REF'), ('H', 'HS')] if all(
        arms[k+'_edge']['vs_'+ctrl]['paired'][st.MAP]['delta_pp'] >= .10 for arms in prior.values())), None)
    if channel is None:
        raise SystemExit('C: no second stage')
    with np.load(path / (st.pool+'.npz')) as tables:
        for name in ('REF', 'HS'):
            st.arrays[name] = tables[name]
            st.results['arms'][name] = prior[st.pool][name]
    D = st.D
    a, b = st.endpoints(channel)
    mask = D['joint'] if channel == 'M' else D['hedge'][:, None]
    r, j = np.nonzero(mask & (abs(a-b) > 1e-12))
    extent, p = D['ext'][r], D['p'][r]
    axis = j % 2
    def movement(x):
        return (x[r, j] - p[np.arange(len(r)), j]) * np.where(j < 2, -1, 1) / extent[np.arange(len(r)), j]
    u, v = movement(D['a']), movement(D['b'])
    sign = np.sign(v-u)
    size = np.log(np.sqrt(extent[:, 0]*extent[:, 1]))
    def quality(ev, x):
        def field(k):
            return np.concatenate([ev[s][k] for s in st.stems])[r]
        boxes = x[r]
        wh = boxes[:, 2:]-boxes[:, :2]
        return np.column_stack([st.C.iou_pairs(boxes, p), field('iou_pred'), field('stability'),
                                field('area')/wh.prod(1)])
    q = np.concatenate([st.S.q3(st.ref[s], st.dims[s], st.S.load_pcs(st.source / 'evidence', s), .5)
                        for s in st.stems])
    X = np.column_stack([np.eye(4)[j], axis, u, v, abs(u), abs(v), v-u, abs(v-u), sign,
                         sign*axis, sign*size, quality(st.v2, D['a']), quality(st.v3, D['b']),
                         q[r], np.eye(12)[D['cls'][r]], size, D['width'][r], D['conf'][r]])
    gt = D['target'][r, j]
    diff = abs(a[r, j]-gt)-abs(b[r, j]-gt)
    labeled, y = abs(diff) > 1e-12, diff > 0
    f = D['fold'][r]
    prob = np.empty(len(r))
    fits = []
    for k in range(5):
        train, test = labeled & (f != k), f == k
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1., max_iter=1000))
        model.fit(X[train], y[train])
        prob[test] = model.predict_proba(X[test])[:, 1]
        check = test & labeled
        fits.append(dict(train=train.sum(), predicted=test.sum(), evaluated=check.sum(),
                         auc=roc_auc_score(y[check], prob[check]), share3=np.mean(prob[test] > .5)))
    choose = prob > .5
    x = a.copy()
    x[r[choose], j[choose]] = b[r[choose], j[choose]]
    if channel == 'H':
        invalid = ~st.legal_hedge(x)
        x[invalid] = a[invalid]
    val = labeled
    st.results.update(channel=channel, sklearn=sklearn.__version__, features=X.shape[1], folds= fits,
                      eligible=len(r), selected3=choose.sum(), evaluated=val.sum(), win3=y[val].mean(),
                      auc=roc_auc_score(y[val], prob[val]), accuracy=np.mean(y[val] == choose[val]),
                      switched_win_rate=y[val & choose].mean(), switched_n=(val & choose).sum(),
                      switched_error_reduction_px=diff[val & choose].mean(), concept_support=(q[r] > 0).mean())
    if channel == 'M':
        st.score('OOF', st.render(x, channel))
    st.score('OOF_HS', st.render(x, channel, add_hs=True))
    v = st.results['arms']['OOF_HS']['vs_HS']
    paired = v['paired']
    st.results['gates'] = dict(auc=st.results['auc'] > .5, auc_folds=sum(e['auc'] > .5 for e in fits) >= 3,
                               effect=paired[st.MAP]['delta_pp'] >= .05, ci=paired[st.MAP]['ci95_pp'][0] > 0,
                               folds=sum(v['folds_pp'] > 0) >= 3, ap50=paired['AP50']['delta_pp'] >= -.1,
                               new=v['new_pp'] > 0, drop2=v['drop2_pp'] > 0,
                               main=channel != 'M' or st.results['arms']['OOF']['vs_REF']['paired'][st.MAP]['delta_pp'] > 0)
    st.C.write_json(st.out.with_suffix('.json'), st.results)
