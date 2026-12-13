"""Select just one new detector by retained, strictly distinct geometric coverage beyond REF/HE/HS."""
from shared import *
inputs=P.read('runs/ops/rpsb-final60-pool-20261208/attempt-06/results/manifest.json')['inputs']
rf=next(q for q in E.baseline_streams(spec) if q['name']=='RF-native-Final')
def banks():
    yield 'ECDet',C.load_source(R,cfg['sources']['ECDet'],stems),cfg['sources']['ECDet']
    for name in ['C3','C4','R45Final','R45Best','RF-native','RF-lowLR100','RGB60','RPSB60']:
        prepared=name.startswith('R45')
        if prepared:
            path=Path('runs/ops/r45-joint-production-20261207/attempt-02/results/prepared')/(name+'-nms70.json.gz')
            sha=inputs[name]['cache_sha256']
        elif name=='RF-lowLR100':
            path=Path('runs/research/rf_medium_lowenc_20261211/epoch100/candidates.json.gz')
            assert P.read(path.with_name('score.json'))['full_h600']
            sha=C.sha(path)
        else:
            rec=rf if name=='RF-native' else inputs[name.replace('60','')]
            path=Path(rec['path']);sha=rec['sha256']
        assert C.sha(path)==sha
        raw=E.unpack(P.read(path));assert set(raw)==set(stems)
        b={s:top_predictions(raw[s] if prepared else nms([x for x in raw[s] if x.confidence>=.001],.70)) for s in stems}
        del raw
        yield name,b,dict(path=str(path),sha256=sha)
def measure(prim,alt):
    before={};after={};inc=out=0
    for s in stems:
        hh=H.hedges(prim[s],alt[s],dims[s],.03,.50,.995)
        pred,f=H.assemble(prim[s],hh)
        before[s]=hh;after[s]=[b for b,v in zip(pred,f) if v]
        inc+=sum(f);out+=len(prim[s])-len(pred)+sum(f)
    return cover(before),cover(after),{'in':inc,'out':out}
def pack(row,t,raw,ref,gate,kept):
    opp=raw[t]-ref[t];allowed=gate[t]-ref[t];post=kept[t]-ref[t]
    row[str(t)]=dict(single_source_cover=len(raw[t]),raw_only_vs_REF=inventory(opp),after_match=len(allowed),after_cap=inventory(post))
    return post
report={'members':{},'pools':{},'selection':'maximize weaker pool post-cap count of (GT,t=.90/.95) beyond REF, HE and HS separately covered sets; require >=20 combined and >=3 folds in each pool, one detector. Counts are GT coverage not TP or AP.'}
refs={};sets={}
for name in names:
    prim,ev=reference(name);refs[name]=prim
    ref=cover(prim);a,b,c=measure(prim,hgroup(prim,ev))
    report['pools'][name]={'REF':{str(t):len(x) for t,x in ref.items()},'HS':{'cap':c}}
    sets[name]={'HS':{t:pack(report['pools'][name]['HS'],t,a,ref,a,b) for t in ref}}
    del ev
for n,bank,identity in banks():
    raw=cover(bank)
    report['members'][n]={'id':identity,'standalone':stats(bank)}
    for name in names:
        prim=refs[name];ref=cover(prim)
        a,b,c=measure(prim,hgroup(prim,None,bank))
        dest=report['pools'][name][n]={'cap':c}
        sets[name][n]={t:pack(dest,t,raw,ref,a,b) for t in ref}
    if n in ['ECDet','C3','C4']:E.save_bank(O/(n+'.json.gz'),bank)
    print(n,report['members'][n]['standalone'],flush=True)
scores={}
for name in names:
    for n,x in sets[name].items():
        r=report['pools'][name][n]
        for t,v in x.items():
            other={j:len(v&q[t]) for j,q in sets[name].items() if j!=n}
            distinct=v-sets[name]['HS'][t]-sets[name]['ECDet'][t]
            r[str(t)].update(overlap=other,distinct_gaps=inventory(distinct),only_this=len(v-set.union(*(q[t] for j,q in sets[name].items() if j!=n))))
        if n in ('ECDet','HS'):continue
        cnt=sum(r[str(t)]['distinct_gaps']['n'] for t in x)
        nf=sum(any(r[str(t)]['distinct_gaps']['folds'][i] for t in x) for i in range(5))
        scores.setdefault(n,[]).append(cnt if nf>=3 else 0)
sel=max(scores,key=lambda n:min(scores[n]))
sel=sel if min(scores[sel])>=20 else None
report.update(distinct_counts=scores,selected=sel)
C.write_json(O/'scan.json',report)
print('selected',sel,scores)
if sel:
    row=report['members'][sel]['id'];p=O/(sel+'.json.gz')
    if not p.exists():
        r=E.unpack(P.read(row['path']))
        E.save_bank(p,{s:top_predictions(r[s] if sel.startswith('R45') else nms([x for x in r[s] if x.confidence>=.001],.70)) for s in stems})
