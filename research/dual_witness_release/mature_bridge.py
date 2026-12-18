"""Adapter around existing exact mature replay. Does not open caches by itself."""
from __future__ import annotations
from dataclasses import replace

from dual_witness import Carrier, Raw, release, same_ticket_control


def raw_bare(rows,*,family,route,queries=None,ordinals=None):
    """One frame from independently pinned pre-native-NMS six-field JSON.

    Explicit original ordinals/query IDs are used when actually exported.
    Otherwise j is the archived candidate index, not a reconstructed flat rank.
    """
    if len(rows)>300 or any(v is not None and len(v)!=len(rows) for v in (queries,ordinals)):
        raise ValueError("not the declared same-forward bounded raw export")
    out=[]
    for j,a in enumerate(rows):
        if len(a)!=6 or int(a[0])!=a[0]:
            raise ValueError("invalid native six-field class contract")
        rank=j if ordinals is None else ordinals[j]
        query=None if queries is None else queries[j]
        if int(rank)!=rank or (query is not None and int(query)!=query):
            raise ValueError("noninteger original native ordinal or query")
        out.append(Raw(family,route,int(rank),int(a[0]),tuple(map(float,a[1:5])),
                   float(a[5]),None if query is None else int(query)))
    return out


def from_mature_core(core, per_stream, stem, raw, *, threshold=.9, expected_stock=None):
    """Capture the *existing* post-credit carrier scores, without reimplementing credit.

    core is the independently pinned mature replay module, switched by the
    caller to the original single pool. Use one frame per single-thread replay.
    """
    stock_nms=core.nms
    captures=[]
    def observe(rows,t):
        if t==threshold: captures.append(tuple(rows))
        return stock_nms(rows,t)
    try:
        core.nms=observe
        stock=core.compose(per_stream,stem,"REF")["REF"]
    finally:
        core.nms=stock_nms
    if expected_stock is not None and stock!=expected_stock:
        raise ValueError("original full-coordinates and score anchor did not replay")
    if len(captures)!=1:
        raise ValueError("terminal NMS seam not uniquely determined")
    originals=captures[0]
    keys={id(x):str(j) for j,x in enumerate(originals)}
    if len(keys)!=len(originals) or any(id(x) not in keys for x in stock):
        raise ValueError("unstable original credit-carrier identity")
    # Unlike a second fit or RC evaluation, this reference uses the exact same
    # object instances returned by the real original submission path.
    rr=[Carrier(str(j),x.category,x.xywh,x.confidence) for j,x in enumerate(originals)]
    result,notes=release(rr,raw,threshold,expected_ids=[keys[id(x)] for x in stock])
    iso,diff=same_ticket_control(rr,raw,threshold,result,notes)
    if notes["action"]=="identity":
        return {"REF": stock, "DWR": stock, "GEOM-same-ticket": stock},dict(notes,control_differs=False)
    def authoritative(changed):
        q=notes["carrier"]
        geom=next(x.xywh for x in changed if x.oid==q)
        fresh=[replace(x,xywh=geom) if str(j)==q else x for j,x in enumerate(originals)]
        out=core.submit(stock_nms(fresh,threshold),0)
        check={id(x):str(j) for j,x in enumerate(fresh)}
        if [check[id(x)] for x in out]!=[x.oid for x in changed]:
            raise ValueError("prototype and authoritative active replay disagree numerically")
        if [(r.category,r.xywh,r.confidence) for r in out]!=[
             (r.category,r.xywh,r.score) for r in changed]:
            raise ValueError("raw application does not preserve terminal values")
        return out
    active=authoritative(result)
    return {"REF":stock,"DWR":active,"GEOM-same-ticket":authoritative(iso)},dict(notes,control_differs=diff)


def smoke():
    from dataclasses import dataclass
    from dual_witness import _nms
    from types import SimpleNamespace

    @dataclass(frozen=True)
    class Box:
        category:int
        xywh:tuple
        confidence:float

    sources=[Box(0,(.5,.5,.35,.3),.93),Box(0,(.508,.5,.35,.3),.72),Box(1,(.32,.5,.35,.3),.82)]
    raw=raw_bare([[0,.5,.5,.35,.3,.35],[0,.524,.5,.35,.3,.14]],family="D",route="d",queries=[4,8])
    raw+=raw_bare([[0,.5005,.5,.35,.3,.81],[0,.5245,.5,.35,.3,.64]],family="R",route="r")
    core=SimpleNamespace()
    def nms(z,t):
        rebuild=[Carrier(str(j),x.category,x.xywh,x.confidence) for j,x in enumerate(z)]
        ids=_nms(rebuild,t,100)[0]
        return [z[int(x.oid)] for x in ids]
    core.nms=nms
    core.submit=lambda x,k:x
    core.compose=lambda v,s,k:{"REF":core.submit(core.nms(v,.9),0)}
    out,note=from_mature_core(core,sources,"fixture",raw,expected_stock=[sources[0],sources[2]])
    assert core.nms is nms
    assert len(out["REF"])==2 and len(out["DWR"])==3 and len(out["GEOM-same-ticket"])==3
    assert out["DWR"][0] is sources[0] and out["DWR"][1] is sources[2]
    assert out["DWR"][2].confidence==sources[1].confidence and note["carrier"]=="1"
    print("PASS adapter captures one existing score seam and preserves original survivor references")


if __name__=="__main__":smoke()
