"""Left-only Hybrid X. Loads sealed B700 geometry and no ground-truth module."""
from pathlib import Path
import pickle
import os
import sys
import time
import numpy as np

ROOT=Path.cwd()
RUN=ROOT/'runs/research'
OUT=Path(__file__).resolve().parent
OLD=RUN/'ap-preservation-a-20261216a'
SPEC='fd723d9486eec70e402ad92c839b3d88f9aa9d59'
sys.path.insert(0,str(OLD))
from decode import C,Box,TS,SCALE,STREAM_W,sparse,scipy_oracle,cpu_total,note
from e05_competition_eval import valid_box
from hx_matching import solve

SOURCE_HASHES=dict(seal='f405831a10e30f8ee8a32b156e6cd18addee169f9e0fdc5b501a0df7694be26a',
                   ledger='643fea98af6a3b5b32c11cda3bf4cf9bc0d8e64969cdb583db4dfe72b4f07791',
                   result='12b2d09dc9fe1f6468216f48fbf04f5b6d2d27661513f323dc255d0bc6bfe183')
ARMS=('Hybrid','W-only')
KINDS=('native_only','WBF_only','overlap')

def write(name,data):
    import json
    with (OUT/name).open('x') as f:
        json.dump(data,f,ensure_ascii=False,allow_nan=False,default=lambda x:x.tolist(),indent=2)
        f.write('\n')

def menu(z, arm):
    """Immutable left coordinates and exact secondary keys; right is unchanged."""
    X,Y,W=z['X'],z['Y'],z['W']
    sample=np.full(len(X),-1.)
    np.maximum.at(sample,z['obs_left'],Y[:,5])
    means=np.full(len(W),-1.)
    np.maximum.at(means,z['obs_cluster'],Y[:,5])
    assert np.all(sample>=.001) and np.all(means>=.001)
    kind, ref, top = {}, {}, {}
    native={tuple(x):j for j,x in enumerate(X)}
    if arm=='Hybrid':
        for k,j in native.items():
            kind[k]=1
            ref[k]=(j,-1)
            top[k]=sample[j]
        assert list(kind)==list(map(tuple,X))
    for j,w in enumerate(W):
        b=Box(int(w[0]),tuple(w[1:5]),1.)
        if not valid_box(b):
            continue
        k=(b.category,*b.xyxy)
        if k in ref and ref[k][0]>=0:
            # The original raw key (including its original score) stays frozen
            # if the mean is exactly the same class and xyxy.
            a,h=ref[k]
            ref[k]=(a,j if h<0 else h)
            kind[k]=3
        elif k not in top or means[j]>top[k]:
            top[k]=means[j]
            kind[k]=3 if k in native else 2
            ref[k]=(-1,j)
    names=sorted(top,key=lambda k:(-top[k],*k))
    raw_keys=[n for n in names if ref[n][0]>=0]
    assert arm=='W-only' or raw_keys==list(map(tuple,X))
    L=np.asarray(names,float).reshape(-1,5)
    K=np.asarray([kind[k] for k in names],np.uint8)
    IX=np.asarray([ref[k] for k in names],np.int16).reshape(-1,2)
    assert len(names)<2**15 and len(W)<2**15 and len(X)<2**15
    return L,K,IX

def graph(L,Y):
    e=sparse(L,Y,TS)
    w=[{} for _ in L]
    for x,j,k in e:
        for g in range(int(Y[j,6])*10,int(Y[j,6])*10+k):
            w[x].setdefault(g,[]).append(j)
    values=[int(a[5]*SCALE)*STREAM_W[int(a[6])] for a in Y]
    for r in w:
        for j in r.values():
            j.sort(key=lambda a:-values[a])
    return w,values,[len(e),sum(p[2] for p in e)]

def decode_frame(z,arm,check=False):
    L,kind,index=menu(z,arm)
    Y=z['Y']
    e,v,cost=graph(L,Y)
    sel,gain,first,last,_blocked,ends,flips,visits,_,ties=solve(e,v,kind=(kind if arm=='Hybrid' else None))
    end=np.asarray(ends,np.int16).reshape(-1,30)
    verify=scipy_oracle(e,sel,end,Y) if check else (0,0)
    den=10*sum(STREAM_W)*SCALE
    regions=np.array([[L[i,0],*(
         C.box_at(Box(int(L[i,0]),(),1.),L[i,1:]).xywh if index[i,0]>=0 else
         z['W'][index[i,1],1:5]), g/den] for i,g in zip(sel,gain)]).reshape(-1,6)
    order=sorted(range(len(sel)),key=lambda j:(-first[sel[j]],sel[j]))
    proposal=index[sel]
    # kind = native only 1 / WBF only 2 / exact-coordinate overlap 3.
    return dict(rows=regions,key=proposal,kind=kind[sel],empty_first=np.array([first[i]/den for i in sel]),
                empty_order=np.array(order,np.int16),entered=end,ties=np.array(ties,np.int16),
                gains=np.array([u/den for u in gain]),selected=np.array(sel,np.int16),
                final_positive=sum(x>0 for x in last),flips=flips,visits=visits,
                n_proposals=len(L),edge_cost=cost,checks=verify)

def frames():
    with (OLD/'sealed.pkl').open('rb') as f:
        for i in range(700):
            name,frame=pickle.load(f);yield name,frame[3]
        assert f.read(1)==b''

def run():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.sched_getaffinity(0)=={6}
    md=C.read(OLD/'seal.json')
    assert md['images']==700 and md['sha']==SOURCE_HASHES['seal'] and md['sha']==C.sha(OLD/'sealed.pkl')
    assert 'exit_status=0' in (OLD/'service.receipt').read_text().splitlines()
    # Import same old code and numerical environment; no historical scores or labels open.
    from threadpoolctl import threadpool_info
    assert all(d['num_threads']==1 for d in threadpool_info())
    sparse(np.zeros((1,5)),np.zeros((1,8)),TS)
    cold=cpu_total();t=time.monotonic()
    pilot=np.zeros((2,2),int)
    remaining=pilot.copy(); checks=np.zeros((2,2),int)
    sums={arm:dict(flips=0,ties=0,rows=0,proposals=0,kinds=[0,0,0],edges=0,threshold_edges=0) for arm in ARMS}
    out=OUT/'hx_sealed.pkl'
    with out.open('xb') as f:
        for i,(name,z) in enumerate(frames()):
            record={}
            for a,arm in enumerate(ARMS):
                d=decode_frame(z,arm,check=i<32)
                record[arm]=d
                q=sums[arm]
                for k,v in dict(flips=d['flips'],ties=int(d['ties'].sum()),rows=len(d['rows']),
                              proposals=d['n_proposals'],edges=d['edge_cost'][0],threshold_edges=d['edge_cost'][1]).items():
                    q[k]+=v
                assert len(d['rows'])<=100 and np.all(d['gains']>0)
                q['kinds']=[v+int((d['kind']==j).sum()) for j,v in enumerate(q['kinds'],1)]
                if i<32:
                    pilot[a]+=d['edge_cost'];checks[a]+=d['checks']
            pickle.dump((name,record),f,protocol=5)
            if i==31:
                f.flush();os.fsync(f.fileno())
                used=cpu_total()-cold;wall=time.monotonic()-t
                # Only unlabelled sparse pair counts beyond the first 32;
                # no held-out decoding used to revise the code or settings.
                for j,(_,frame) in enumerate(frames()):
                    if j<32:continue
                    for a,arm in enumerate(ARMS):
                        L,*_=menu(frame,arm)
                        e=sparse(L,frame['Y'],TS)
                        remaining[a]+=[len(e),sum(z[2] for z in e)]
                factor=max(668/32,float((remaining/pilot).max()))
                projected=cpu_total()+1.2*(factor*used+90)
                projected_wall=time.monotonic()-float(os.environ['T0'])+1.2*(factor*wall+110)
                ok=projected<590 and projected_wall<700 and (f.tell()*(1+1.2*factor)+64*2**20)<.39*2**30
                write('admission.json',dict(spec=SPEC,source=os.environ['FROZEN_SHA'],pass32=ok,
                    cold_cpu_s=cold,pilot_cpu_s=used,pilot_wall_s=wall,pilot=pilot,remaining=remaining,
                    factor=factor,forecast_cpu_s=projected,forecast_wall_s=projected_wall,scipy=checks,
                    source_asset_sha=md['sha'],first32_stats=sums))
                note('HX exact 32 B label-free',ok,checks,projected,projected_wall)
                if not ok:raise SystemExit(32)
            assert f.tell()<.32*2**30
            if (i+1)%100==0:note('HX decoded',i+1)
    write('hx_seal.json',dict(spec=SPEC,code=os.environ['FROZEN_SHA'],images=700,sha=C.sha(out),bytes=out.stat().st_size,arms=sums,cpu_s=cpu_total()))
    note('HX outputs sealed')

if __name__=='__main__':
    run()
