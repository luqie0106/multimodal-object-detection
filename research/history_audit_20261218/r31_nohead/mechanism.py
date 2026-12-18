"""Same WBF pool and production backend, ignoring only the original credit response."""
from collections import Counter


def compose_both(core, source, stem):
    """Replay the genuine REF, capture its pre-credit pool, and compete once on raw scores."""
    original=core.make_pool
    captured=[]
    def remember(*args,**kwargs):
        real=original(*args,**kwargs)
        if captured:raise ValueError('unexpected second production pool')
        captured.append(real)
        return real
    core.make_pool=remember
    try:
        ref=core.compose(source,stem,'REF')['REF']
    finally:
        core.make_pool=original
    if len(captured)!=1:raise ValueError('no true pre-credit proposal pool')
    rows,kinds=captured[0]
    if len(rows)!=len(kinds) or any(int(k) not in (0,1,2) for k in kinds):
        raise ValueError('unknown ordinary native/WBF proposal kind')
    # Identity on scores: raw WBF / original normalized native-bypass confidence.
    # A constant credit 1 gives sqrt(s), NOT the raw observable s or the exact cutoff.
    nohead=core.submit(core.nms(rows,.9),0)
    m={(x.category,x.xywh):int(kind) for x,kind in zip(rows,kinds)}
    if len(m)!=len(rows):raise ValueError('stock pre-credit pool did not deduplicate geometry')
    p={id(x):int(k) for x,k in zip(rows,kinds)}
    a=Counter(m[(x.category,x.xywh)] for x in ref)
    b=Counter(p[id(x)] for x in nohead)
    new_keys={(x.category,x.xywh) for x in nohead}
    ref_keys={(x.category,x.xywh) for x in ref}
    actions=Counter(proposals=len(rows), images=1,stock_rows=len(ref),raw_rows=len(nohead),
        changed_images=int(nohead!=ref),changed_membership_images=int(new_keys!=ref_keys),
        new_geometries=len(new_keys-ref_keys),lost_geometries=len(ref_keys-new_keys),
        stable_geometries=len(new_keys&ref_keys))
    for k,name in [(0,'wbf'),(1,'c4'),(2,'best79')]:
        actions.update({'ref_'+name:a[k],'nohead_'+name:b[k],
                        'introduced_'+name:sum(m[q]==k for q in new_keys-ref_keys),
                        'dropped_'+name:sum(m[q]==k for q in ref_keys-new_keys)})
    return ref,nohead,actions
