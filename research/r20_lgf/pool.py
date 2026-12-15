"""Only after G-C. Two frozen E0 pools, geometric-only decision and full-chain readout."""
from run import *
from types import SimpleNamespace
sys.path.insert(0,str(ROOT/'runs/research/round18-e0-20261214b'))
import e0
from postproc_eval import CUTOFF,submit

# Best is the Route2 L RGBIR 1280 sidecar, not R28 X (see FREEZE).
M={'ECDet':0,'RF-native-Final':1,'XFinal':2,'C3':2}

@torch.no_grad()
def apply(stem,ref,mem,stream,small,frozen,logs):
    models,stats=frozen
    rows=[];slices=[]
    for j,c in enumerate(mem):
        ids=[i for i,r in enumerate(c) if stream[int(r[3])] in M]
        if len(ids)<2:continue
        a=c[ids].copy();a[:,3]=[M[stream[int(x)]] for x in a[:,3]]
        rows.append(Cluster(stem,j,ref[j],small,a));slices.append(ids)
    new=ref.copy();shares=[c[:,1,None]/c[:,1].sum()*np.ones((1,4)) for c in mem]
    if not rows:return new,shares
    batch=Batch(rows);batch.normalize(stats)
    delta=torch.stack([batch.delta(net,slice(None)) for net in models]).mean(0)
    shifted=(batch.q.clamp_min(1e-20).log()[...,None]+delta).masked_fill(~batch.m[...,None],-torch.inf)
    alpha=shifted.softmax(1).double().numpy()
    for i,(r,ids) in enumerate(zip(rows,slices)):
        j=r.row;a=shares[j].copy();m=a[ids].sum(0)
        a[ids]=alpha[i,:len(ids)]*m
        logs['eligible']+=1;logs['mapped_mass_sum']+=float(m[0])
        logs['max_mass_error']=max(logs['max_mass_error'],float(abs(a.sum(0)-1).max()))
        assert logs['max_mass_error']<1e-6
        b=(a*mem[j][:,4:]).sum(0)
        if (b[2:]<=b[:2]).any():logs['fallback']+=1;continue
        new[j]=box_at(ref[j],b.clip(0.,1.));shares[j]=a
    return new,shares

def rank(s,boxes,st,total):
    pool,kinds=e0.F.make_pool(boxes,st['c4'][s],st['best'][s],total,st['best_weight'])
    feature=e0.F.pool_features(pool,st['streams'][st['r6']][1][s],st['streams'][st['r7']][1][s],kinds,st['method'])
    prob=st['heads'][st['fold'][s]].predict(feature)
    ranked=[replace(b,confidence=float(np.sqrt(b.confidence*np.clip(v,.001,1)))) for b,v in zip(pool,prob)]
    kept=nms(ranked,.9);final=submit(kept,0)
    ranks={id(b):i for i,b in enumerate(sorted(ranked,key=lambda r:-r.confidence))}
    inside={id(p):(i,r) for i,(p,r) in enumerate(zip(pool,ranked))}
    survived={id(v) for v in kept};top={id(v):i for i,v in enumerate(final)}
    back={};ledger={}
    for j,b in enumerate(boxes):
        if id(b) not in inside:continue
        i,r=inside[id(b)];k=top.get(id(r))
        ledger[j]=dict(pre=i,rank=ranks[id(r)],nms=id(r) in survived,cut=r.confidence>CUTOFF,top=k)
        if k is not None:back[k]=j
    return final,back,ledger

def replay(name,frozen):
    st=e0.C.STATE;old=e0.old[e0.pools[name]];job=old['job']
    path=e0.historical/e0.pools[name]/'predictions.json.gz'
    assert sha(path)==old['prediction_sha256']
    saved=E.unpack(load(path))
    domain=SimpleNamespace(stems=e0.stems,gt=e0.gt)
    _,_,domain.draws,domain.masks=partition(e0.stems,e0.gt,'H')
    _,_,dims=annotation('H')
    streams=st['streams']+[(n,st['candidates'][n],w) for n,w in job['r45']]+[('ECDet',e0.ec,2.)]
    names=[n for n,_,_ in streams];ww=[w for _,_,w in streams]
    assert abs(sum(ww)-old['wbf_total_weight'])<1e-8 and sum(w for n,_,w in streams if n in M)==14
    pools={v:{} for v in ['W0','D4','D4prime']};ledger={k:{str(t):Counter() for t in e0.TH} for k in pools}
    logs=Counter();rows=[]
    for s in e0.stems:
        per=[source[s] for _,source,_ in streams]
        ref,mem,_=trace(per,ww,False)
        new,shares=apply(s,ref,mem,names,dims[s]==(640,360),frozen,logs)
        f,idx,rec=rank(s,ref,st,sum(ww));full,_,dynamic=rank(s,new,st,sum(ww))
        assert len(f)==len(saved[s]) and all(b.category==c.category for b,c in zip(f,saved[s]))
        for b,c in zip(f,saved[s]):
            logs['max_ref_error']=max(logs['max_ref_error'],abs(b.confidence-c.confidence),*(abs(x-y) for x,y in zip(b.xywh,c.xywh)))
        assert logs['max_ref_error']<1e-7
        pools['W0'][s]=f;pools['D4prime'][s]=full
        pools['D4'][s]=[replace(b,xywh=new[idx[i]].xywh) if i in idx else b for i,b in enumerate(f)]
        # Native supplements still participate in REF assignment; R,D,U only for WBF rows.
        rows.extend(c for c in match(s,f,[mem[idx[i]] if i in idx else [] for i in range(len(f))],e0.gt[s],dims[s]==(640,360)) if len(c.a))
        owners={(int(r[0]),tuple(r[4:])):(j,i) for j,group in enumerate(mem) for i,r in enumerate(group) if int(r[3])==len(per)-1}
        other=E.quality(e0.gt[s],[b for z in per[:-1]+[st['c4'][s],st['best'][s]] for b in z if b.confidence>=.001])
        for t in e0.TH:
            for g,i in e0.match(s,e0.ec[s],t).items():
                if other[g]>=t:continue
                src=e0.ec[s][i];key=src.category,tuple(np.clip(src.xyxy,0.,1.))
                for k,v in pools.items():
                    track={}
                    if key in owners:
                        j,h=owners[key];q=mem[j][:,1]
                        share=q[h]/q.sum() if k=='W0' else shares[j][h].mean()
                        track[i]=dict(box=(ref if k=='W0' else new)[j],support=len(q),weight=float(share),
                                      **(dynamic if k=='D4prime' else rec).get(j,{}))
                    e0.account(s,e0.ec[s],g,i,t,track,v[s],e0.match(s,v[s],t),ledger[k][str(t)])
    out={};logs['fallback_fraction']=logs['fallback']/max(logs['eligible'],1)
    for arm,pred in pools.items():
        v,dist=scores(domain,pred)
        if arm!='D4prime':v['geometry_by_stream']=geometry_stats(rows,pred)
        out[arm]=dict(v,draws=dist)
        E.save_bank(RESULT/f'{name}_{arm}.json.gz',pred)
    c=contrast(out,'D4','W0');d=c['delta_pp'];sub=c['strata_delta']
    return dict(arms=compact(out),ledger=ledger,geo=c,full_chain=contrast(out,'D4prime','W0'),sources=names,
                gate=dict(gain=d[0]>=.05,new=sub['new'][0]>=0,folds=sum(sub[f'fold{i}'][0]>0 for i in range(5))>=3,safety=d[1]>=-.05),
                accounting=logs)

def main():
    info=read(RESULT/'lgf.json');assert info['status']=='G-C_passed'
    name=info['D1']['gate']['winner'];models=[]
    for seed in range(3):
        ck=torch.load(RESULT/f'B_all_{name}_{seed}.pt',map_location='cpu',weights_only=True)
        stats=ck['stats'];n=LGF(name,len(stats[0]));n.load_state_dict(ck['state']);models.append(n.eval())
    assert sha(Path(e0.__file__))=='ed250d31566f987b7547abc25341c4004bf129c453a1a9ed5a53ae2cfa37f5ae'
    e0.out=RESULT
    (RESULT/'protocol.md').write_bytes(Path(e0.__file__).with_name('protocol.md').read_bytes())
    e0.setup()
    for pool in ('P2E2','P13E2'):
        p=RESULT/f'{pool}.json'
        if not p.exists():write(p,replay(pool,(models,stats)))
        info.setdefault('D4',{})[pool]=read(p)
    info['status']='request_production_approval' if all(all(x['gate'].values()) for x in info['D4'].values()) else 'stop_G-D'
    write(RESULT/'lgf.json',info)
    print('STATUS',info['status'],flush=True)
if __name__=='__main__':main()

