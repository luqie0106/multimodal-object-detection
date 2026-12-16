"""R3 X×RF2. Compute only after owner approval; no label reads on this path."""
from pathlib import Path
from collections import defaultdict
import gzip
import inspect
import json
import os
import pickle
import sys
import time
import numpy as np

ROOT=Path.cwd(); RUN=ROOT/'runs/research'; OUT=Path(__file__).resolve().parent
LEG=RUN/'ap-preservation-a-20261216a'; HX=RUN/'ap-hybrid-x-20261216a'
RF=RUN/'rf2-a-to-f-20261216a'; REPAIR=RUN/(RF.name+'-report-repair')
SPEC='69e3b9c06c7c8c0959fafa826dab181ac41afcda'
HASH=dict(raw1='e14f04135ac548de558c494e4b9dbda4af247319680f76cf7b5b0abdb8f82c47',
          hx_ledger='c14b7b668f53e5560ed4c274350928dc45b625e417ab49ea4c2fdd336ae27c63',
          legacy_ledger='643fea98af6a3b5b32c11cda3bf4cf9bc0d8e64969cdb583db4dfe72b4f07791',
          rf_arrays='2345d205a83fc65b1ea7c46cb723cd569dbf0805e30b0a84eda58d1395695a42',
          legacy_seal='f405831a10e30f8ee8a32b156e6cd18addee169f9e0fdc5b501a0df7694be26a',
          sp='cb78a85c3c9f4eebb80cc63fd0988811d5cf66459f26308785f6f73c72e015fb',
          hx_decode='b5bfc54964b9e0fe573b36df13b27263e5ef69931576defcfb124f382291f146',
          hx_match='afefaf49ebd03ef183664a03a8c439ca2f59a88d74a7410c4166b3d0f4551edf')
EXPECTED=dict(pairs='c659ed5cb97718f57089375a793356c7178b5893314057dcd8e94198a36357f4',
    origins='3d17b178213437b77732dfcf033a2b36f75d610ed821ac2af9f0eb4cc5a45260',
    pred='66609726ee245c38cdf5c8baa5619ee78adf51c6fb70e3a79a6cf5a205d57018',
    winner='2dc4fbf4fa793891e2a1d24e5ea2eba8a7ec67f9933a478bd6772eb694ef7ec6',
    flow='6c22fd1fd3f8a3c45f32a8cfdac9eceee8e9c9e8067b4beaaca5bec57ecd672f')
RF_FILES=dict(pairs='unlabeled_pairs.json.gz',origins='cluster_origins.json.gz',
    pred='predictions.json.gz',winner='winning_gt.json.gz',flow='flow.json.gz')
ARMS=('X1','X01','M01','U01'); WT=(2,4,4)
BUDGET=dict(core=720,wall=900,ram=3*2**30,disk=int(.80*2**30))
# Immutable actual TX costs of the only earlier attempt; include in this run.
PRIOR_CPU_S=7.429757
PRIOR_WALL_S=7.755953
PRIOR_DISK_B=38625

sys.path[:0]=[str(HX),str(LEG),str(RF/'src')]
import decode as D
import hx_decode as H
from decode import C,Box,TS,SCALE,scipy_oracle,cpu_total,note
from e05_competition_eval import top_predictions
from matching import solve as match
from hx_matching import solve as match_x

def verify(p,sha):
    assert len(sha)==64 and C.sha(p)==sha, p
def save(p,v):
    with (OUT/p).open('x') as f:
        json.dump(v,f,indent=2,allow_nan=False,default=lambda x:x.tolist())
        f.write('\n')
def load_gzip(which):
    import hashlib
    with gzip.open(REPAIR/RF_FILES[which],'rb') as f:z=f.read()
    assert hashlib.sha256(z).hexdigest()==EXPECTED[which],which
    return json.loads(z)
def row(b):return [b.category,*b.xywh,b.confidence]
def xy(b):
    corner=tuple(max(0.,min(1.,float(x))) for x in b.xyxy)
    if not corner[0]<corner[2] or not corner[1]<corner[3]:return None
    return b.category,*corner
def identity(ids):return [[str(k),int(v)] for k,v in ids]

def streams(per,rf_merged=False):
    # Every original stream keeps its pre-NMS raw-row index. R01 is the
    # sole synthetic stream: exactly one RF ticket per retained fused row,
    # with the original output ordinal and its full immutable source tuple.
    assert len(per)==3
    p=[]; line=[]
    for family,v in enumerate(per):
        by={}
        origins={}
        seen=set()
        for n,(b,ids) in enumerate(v):
            src=tuple((str(k),int(j)) for k,j in ids)
            assert src and min(j for k,j in src)>=0 and src not in seen
            seen.add(src)
            if family==1 and rf_merged:
                assert tuple(k for k,j in src) in (('R0',),('R1',),('R0','R1'))
                same_slot_id=n
            else:
                assert len(src)==1 and src[0][0] in (('F',),('R0','R1'),('D',))[family]
                same_slot_id=src[0][1]
            assert .001<=b.confidence<=1.
            k=xy(b)
            if k is not None and (k not in by or b.confidence>by[k][0].confidence):
                by[k]=(b,same_slot_id)
                origins[k]=identity(src)
        assert len({idx for box,idx in by.values()})==len(by)
        p.append(by);line.append(origins)
    X,Y=D.inputs(p)
    lin=[]
    for a in Y:
        lin.append(line[int(a[6])][tuple(a[:5])])
    return X,Y,p,lin

def exact_legacy(stem,x,y,z):
    # Do not compare sorted multisets or relax floating point identity.
    # Compare every ordered field, then preserve the original exact test.
    for name,new,old,cols in (
            ('X',x,z['X'],('category','x1','y1','x2','y2')),
            ('Y',y,z['Y'],('category','x1','y1','x2','y2','score','stream','raw_row'))):
        assert new.shape==old.shape,(stem,name,'shape',new.shape,old.shape)
        for j,k in enumerate(cols):
            m=np.flatnonzero(new[:,j]!=old[:,j])
            if len(m):
                i=int(m[0]);raise AssertionError((stem,name,'ordered',k,i,int(len(m)),new[i,j],old[i,j]))
        assert np.array_equal(new,old),(stem,name,'ordered full identity')

def capture_fused(P,left,right):
    # Add an observer only at return, without changing any pairing/filtering.
    from types import SimpleNamespace
    f=inspect.getsource(P.fused)
    a='    return [(b,index[id(b)]) for b in kept],stat'
    assert f.count(a)==1
    f=f.replace(a,'    observer(A,B,m,out,eligible,kept)\n'+a)
    memo={}
    def trace(A,B,m,out,eligible,kept):
        memo.update(pairs=[[identity(A[i][1]),identity(B[j][1])] for i,j in m.items()],
                    merged=[[row(b),identity(o),int(b.confidence>=.001),int(id(b) in keep)]
                          for keep in [set(map(id,kept))] for b,o in out])
    env=P.fused.__globals__.copy();env['observer']=trace
    exec(compile(f,'<reviewed exact p.fused + read-only observer>','exec'),env)
    kept,stat=env['fused'](SimpleNamespace(c=C),left,right)
    return kept,memo,stat

def pool(per,expected,expected_orig,check,rf_merged=False):
    X,Y,p,lin=streams(per,rf_merged)
    refs,ms,err=C.trace([[b for b,_ in v.values()] for v in p],WT,verify=check)
    assert [row(b) for b in refs[:100]]==expected and refs[:100]==top_predictions(refs), 'ordered P1/P01 drift'
    lookup={(int(a[6]),*a[:5]):j for j,a in enumerate(Y)}
    cluster=np.full(len(Y),-1,np.int16)
    cite=[[] for _ in ms]
    for q,mm in enumerate(ms):
        for cat,c,w,tag,*box in mm:
            j=lookup[(int(tag),cat,*box)]
            assert cluster[j]<0 and Y[j,5]*w==c and WT[int(tag)]==w
            cluster[j]=q
            if q<100:
                cite[q].append([int(tag),float(c),lin[j]])
    assert (cluster>=0).all() and cite[:100]==expected_orig, 'RF or WBF source identity drift'
    obs={tuple(v):i for i,v in enumerate(X)}
    left=np.array([obs[tuple(a[:5])] for a in Y],np.int16)
    return dict(W=np.array([row(b) for b in refs]).reshape(-1,6),X=X,Y=Y,obs_cluster=cluster,obs_left=left,lin=lin,parity=err)

def plain(z,check):
    e,v,cost=H.graph(z['X'],z['Y'])
    s,g,p,_,_,ent,n,_vis,_cl=match(e,v)
    end=np.array(ent,np.int16).reshape(-1,30)
    num=scipy_oracle(e,s,end,z['Y']) if check else (0,0)
    p0=[C.box_at(Box(int(z['X'][j,0]),(),val/(100*SCALE)),z['X'][j,1:]) for j,val in zip(s,g)]
    return dict(rows=np.array([row(b) for b in p0]).reshape(-1,6),
                key=np.c_[s,np.full(len(s),-1,dtype=np.int16)].astype(np.int16),
                kind=np.ones(len(s),np.uint8),entered=end,checks=num,edge_cost=cost,flips=n)

def paths():
    with (LEG/'sealed.pkl').open('rb') as f:
        for n in range(700):
            s,item=pickle.load(f);yield s,item[3]
        assert f.read(1)==b''

def load_inputs():
    approval=C.read(OUT/'approved_runtime.json')
    assert approval.get('approved') is True and approval.get('protocol')==SPEC
    assert approval.get('source')==os.environ.get('FROZEN_SHA') and approval.get('owner_approval_id')
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and len(os.sched_getaffinity(0))==1
    from threadpoolctl import threadpool_info
    assert all(q['num_threads']==1 for q in threadpool_info())
    validate=C.read(REPAIR/'verified.json')
    assert validate['status']=='RECOVERED_FROZEN_STOP' and validate['recovered_exit_code']==0
    assert validate['B_candidate_sha256']==HASH['raw1']
    assert validate['ap_arrays_sha256']==HASH['rf_arrays']
    verify(HX/'hx_decode.py',HASH['hx_decode']);verify(HX/'hx_matching.py',HASH['hx_match'])
    verify(LEG/'sealed.pkl',HASH['legacy_seal'])
    verify(RF/'src/s_pair.py',HASH['sp'])
    verify(RF/'A/B.json.gz',HASH['raw1'])
    raw0=C.read(RF/'A/B.json')
    assert raw0['sha']==HASH['raw1'] and raw0['images']==700 and raw0['rows']==208360
    import s_pair as P
    assert Path(P.__file__).resolve()==(RF/'src/s_pair.py').resolve()
    with (RF/'base.pkl').open('rb') as f:
        bank,P0,memo=pickle.load(f)
    assert set(bank)=={'F','R0','D'} and len(P0)==700
    raw=D.read(RF/'A/B.json.gz')
    rr=C.E.unpack(raw.get('rows',raw))
    assert rr.keys()==P0.keys()
    assert sum(map(len,rr.values()))==208360
    R1={}
    for s,d in rr.items():
        ids={id(b):i for i,b in enumerate(d)}
        R1[s]=[(b,(('R1',ids[id(b)]),)) for b in C.nms([b for b in d if b.confidence>=.001],.70)]
    return bank,R1,P0,P

def run():
    bank,R1,P0,P=load_inputs()
    source_pred=load_gzip('pred')
    orig=load_gzip('origins')
    pairs=load_gzip('pairs')
    historical_flow=load_gzip('flow')
    old_pred={k:source_pred[k] for k in ('P1','P01')};del source_pred
    H.sparse(np.zeros((1,5)),np.zeros((1,8)),TS)
    cold=cpu_total(); t0=time.monotonic()
    checks=np.zeros((4,2),int);pilot=np.zeros((4,2),int)
    observed=np.zeros((4,2),int)
    def pair_scale(states):
        # Count the *possible same-class* observation pairs as a no-label
        # workload proxy; R01 merging only reduces this upper menu size.
        mass=0
        for s in states:
            p=Counter(b.category for src in (bank['F'][s],bank['R0'][s],bank['D'][s],R1[s]) for b,_ in src)
            mass+=sum(n*n for n in p.values())
        return mass
    from collections import Counter
    names=list(P0)
    scale_prior=pair_scale(names[32:])/pair_scale(names[:32])
    f=OUT/'joint-sealed.pkl'
    with f.open('xb') as out:
        for i,(s,z0) in enumerate(paths()):
            F,D0,R0=[bank[k][s] for k in ('F','D','R0')];R=R1[s]
            # Link frozen base.pkl constituents directly to the already
            # verified label-blind original three-source sealed identities.
            x,y,_,lin0=streams((F,R0,D0))
            exact_legacy(s,x,y,z0)
            assert [row(b) for b in P0[s]]==z0['W'][:100].tolist()
            RR,trace,stat=capture_fused(P,R0,R)
            assert trace['pairs']==pairs[s] and all(v==historical_flow[s][k] for k,v in stat.items())
            p1=pool((F,R,D0),old_pred['P1'][s],orig[s]['P1'],i<32)
            p01=pool((F,RR,D0),old_pred['P01'][s],orig[s]['P01'],i<32,rf_merged=True)
            r=dict(X1=H.decode_frame(p1,'Hybrid',i<32),X01=H.decode_frame(p01,'Hybrid',i<32),
                   M01=plain(p01,i<32),U01=H.decode_frame(p01,'W-only',i<32))
            for j,k in enumerate(ARMS):
                a=r[k];observed[j]+=a['edge_cost']
                if i<32:checks[j]+=a['checks'];pilot[j]+=a['edge_cost']
            rec=dict(arms=r,RF_merge=trace,out_source_pairing=stat,
                X01_candidates={k:p01[k] for k in ('X','Y','W','lin','obs_left','obs_cluster')},
                X1_mean_and_native=(p1['W'],p1['X']),R0=[row(b) for b,_ in R0],R1=[row(b) for b,_ in R])
            pickle.dump((s,rec),out,protocol=5)
            assert out.tell()<int(.70*2**30)
            if i==31:
                assert names[i]==s
                out.flush();os.fsync(out.fileno())
                elapsed=time.monotonic()-t0; spend=cpu_total()-cold
                # Use pair Cartesian product size allowed by class as a
                # label-free density guard later at each progress checkpoint;
                # first 32 do not assume cheaper unseen frames.
                factor=max(668/32,scale_prior)
                forecast=PRIOR_CPU_S+cpu_total()+1.2*(spend*factor+90)
                wall=PRIOR_WALL_S+time.monotonic()-float(os.environ['T0'])+1.2*(elapsed*factor+110)
                ok=forecast<690 and wall<870 and PRIOR_DISK_B+out.tell()*(1+1.2*668/32)+32*2**20<BUDGET['disk']
                save('admission.json',dict(pass32=ok,scipy=checks,pilot=pilot,estimate_cpu_s=forecast,
                                           estimate_wall_s=wall,pilot_cpu_s=spend,cold_cpu_s=cold,unlabelled_pair_scale=scale_prior))
                if not ok:raise SystemExit(32)
            if (i+1)%100==0:
                # Conservative remaining cost under the higher of actual
                # per-image and sparse-edge rates seen so far this run.
                est_ratio=max((699-i)/(i+1), float(((699-i)*pilot/32/np.maximum(observed,1)).max()))
                assert PRIOR_CPU_S+cpu_total()+1.2*(est_ratio*(cpu_total()-cold)+90)<700, 'later exact edge burden exceeded'
                note('R3 sealed',i+1)
    save('seal.json',dict(source=os.environ['FROZEN_SHA'],spec=SPEC,images=700,sha=C.sha(f),
                           source_parity_700=True,proposals=ARMS,edges=observed,cpu_s=cpu_total()))

if __name__=='__main__':
    run()
