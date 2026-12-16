"""Unlabelled B700 decoding. No GT, OOF scores, calibration or model execution."""
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path
import numpy as np
from numba import njit
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_info
from matching import solve

ROOT = Path.cwd()
RUN = ROOT / 'runs/research'
OUT = Path(__file__).resolve().parent
R20 = RUN/'r20-lgf-20261215a'
sys.path[:0] = [str(R20/'src'), str(ROOT)]
import clusters as C
from e05_competition_eval import IOU_THRESHOLDS, top_predictions, iou, Box
from r15_score import read

SPEC = '67e6ee7e9d257b2183d804414cc1263b84d02a82'
FILES = {
    'F': (RUN/'r19-lf-e0-20261215a/inputs/B.json', '75abddeb667e48ec0f2065b59aae091b17f530c2e5cbe535092d7d3c433f0ddc'),
    'R': (R20/'R/B.json.gz', 'a302bed6aabf1ddbc8f37e049430acd7bcfe398435ab6129f07fc2177f4c84c7'),
    'D': (R20/'D/B.json.gz', '51e15e9dd2259de5e5b1b3ad8bacc86d9e7fd43e44a0dd38436a89a252db9cb0'),
    'order': (RUN/'r24-a-20261215/parents.npz', 'fb3666d928812f9f0ad4d05b6855e2f3d830dd3fe5847c1c884e032af231302a'),
    'trace': (R20/'src/clusters.py', '8bdc5434914083740df6e766058772a17040cb89521f6e5103d5ab2c24e3005f'),
    'E05': (ROOT/'e05_competition_eval.py', '22e1ed8895aa9081875fd4385369caa3cf64fad89a6a3bbbd102f1f57ce728a2'),
}
SCALE = 2**62
TS = np.array(IOU_THRESHOLDS)
STREAM_W = [2,4,4]

def note(*a):
    print(*a, 'cpu_s', round(time.process_time(),3), flush=True)

def write(name, obj):
    with (OUT/name).open('x') as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False, indent=2, default=lambda x:x.tolist())
        f.write('\n')

def cpu_total():
    path=Path('/proc/self/cgroup').read_text().strip().split('::')[1].lstrip('/')
    stats=Path('/sys/fs/cgroup')/path/'cpu.stat'
    return int(dict(x.split() for x in stats.read_text().splitlines())['usage_usec'])/1e6

def load(src, names):
    doc = read(FILES[src][0])
    rows = doc.get('rows', doc)
    assert set(rows)==set(names)
    result = {}
    counts = [0,0,0]
    for s in names:
        vals = rows[s]
        assert all(len(a)==6 and all(map(math.isfinite,a)) and 0<=a[0]<12 and a[0]==int(a[0])
                   and 0<=a[5]<=1 and a[3]>0 and a[4]>0 for a in vals)
        boxes = C.E.unpack({s:vals})[s]
        ids = {id(b):i for i,b in enumerate(boxes)}
        kept = C.nms([b for b in boxes if b.confidence>=.001],.70)
        unique = {}
        for b in kept:
            corner = tuple(max(0.,min(1.,v)) for v in b.xyxy)
            if corner[0]>=corner[2] or corner[1]>=corner[3]:
                continue
            key = (b.category,*corner)
            if key not in unique or b.confidence > unique[key][0].confidence:
                unique[key] = (b,ids[id(b)])
        result[s] = unique
        for k,n in enumerate((len(vals),len(kept),len(unique))):
            counts[k]+=n
    note(src,'raw/NMS70/unique',counts)
    return result,counts

@njit
def sparse(X,Y,T):
    # Only class-compatible pairs with enough area and overlap can make an edge.
    # Store one threshold-count per sparse pair, never a dense assignment table.
    out = []
    for i in range(len(X)):
        a = X[i]
        area = (a[3]-a[1])*(a[4]-a[2])
        for j in range(len(Y)):
            b = Y[j]
            if a[0] != b[0]:
                continue
            other = (b[3]-b[1])*(b[4]-b[2])
            if min(area,other) < .5*max(area,other):
                continue
            w = min(a[3],b[3])-max(a[1],b[1])
            h = min(a[4],b[4])-max(a[2],b[2])
            if w<=0 or h<=0:
                continue
            overlap = w*h
            ratio = overlap/(area+other-overlap)
            k=0
            while k<10 and T[k]<=ratio:
                k+=1
            if k:
                out.append((i,j,k))
    return out

def inputs(per):
    # Y: [class, x1,y1,x2,y2, score, global_stream_index, raw_row].
    rows=[]; highest={}; source={}
    for m,stream in enumerate(per,3-len(per)):
        for k,(b,j) in stream.items():
            rows.append((*k,b.confidence,m,j))
            highest[k]=max(highest.get(k,0.),b.confidence)
            source.setdefault(k,(m,j))
    keys=sorted(highest,key=lambda k:(-highest[k],*k,*source[k]))
    X=np.array(keys,dtype=float).reshape(-1,5)
    Y=np.array(rows,dtype=float).reshape(-1,8)
    return X,Y

def scipy_oracle(edges,order,terms,Y):
    # Independent per-component optimal assignment on actual accepted prefixes.
    # Empty matches are equivalent to zero-cost completion of the rectangular
    # matrix because all incident edge weights are positive and matches optional.
    checked=changes=0
    for g in range(30):
        rev={}
        for i,e in enumerate(edges):
            for j in e.get(g,()):
                rev.setdefault(j,[]).append(i)
        covered=set()
        for start in order:
            if start in covered or not edges[start].get(g):
                continue
            comp=[start]; right=set()
            covered.add(start)
            for x in comp:
                for y in edges[x][g]:
                    if y not in right:
                        right.add(y)
                        for z in rev[y]:
                            if z not in covered:
                                covered.add(z)
                                comp.append(z)
            if max(len(comp),len(right))>64:
                continue
            col={r:i for i,r in enumerate(sorted(right))}
            active=set(comp)
            matrix=np.zeros((len(comp),len(col)))
            prev=acc=0.; count=0
            for k,x in enumerate(order):
                if x not in active:
                    continue
                for y in edges[x][g]:
                    matrix[count,col[y]]=Y[y,5]
                count+=1
                a,b=linear_sum_assignment(matrix[:count],maximize=True)
                now=matrix[a,b].sum()
                endpoint=terms[k,g]
                gain=Y[endpoint,5] if endpoint>=0 else 0.
                if gain>matrix[count-1].max():
                    changes+=1
                acc+=gain
                assert abs(now-acc)<1e-10 and abs(now-prev-gain)<1e-10
                checked+=1
                prev=now
    assert checked or not order
    return checked,changes

def decode(per,check):
    n=len(per); ww=STREAM_W[-n:]
    X,Y=inputs(per)
    proposals={tuple(k):i for i,k in enumerate(X)}
    obs={(int(row[6]),*row[:5]):j for j,row in enumerate(Y)}
    # R24-B did not archive full pre-Top100 row/cluster traces. Reconstruct
    # W2 & W3 identically. One3 uses ALL original cluster memberships.
    refs,clusters,err=C.trace([[b for b,_ in s.values()] for s in per],ww,verify=check)
    assert len(refs)==len(clusters) and top_predictions(refs)==refs[:100]
    cluster_for_y=np.full(len(Y),-1,np.int16)
    for k,members in enumerate(clusters):
        for cat,q,w,stream,*corner in members:
            y=obs[(int(stream)+3-n,cat,*corner)]
            assert Y[y,5]*w==q and cluster_for_y[y]<0
            cluster_for_y[y]=k
    assert np.all(cluster_for_y>=0)
    left_for_y=np.asarray([proposals[tuple(a[:5])] for a in Y],dtype=np.int16)
    exclude=[set() for _ in X]
    for j,i in enumerate(left_for_y):
        exclude[i].add(int(cluster_for_y[j]))
    sparse_pairs=sparse(X,Y,TS)
    edges=[{} for _ in X]
    for i,j,k in sparse_pairs:
        base=int(Y[j,6])*10
        for g in range(base,base+k):
            edges[i].setdefault(g,[]).append(j)
    values=[int(a[5]*SCALE)*STREAM_W[int(a[6])] for a in Y]
    for row in edges:
        for nb in row.values():
            nb.sort(key=lambda j:-values[j])
    out=dict(X=X,Y=Y,W=np.array([[b.category,*b.xywh,b.confidence] for b in refs]).reshape(-1,6),
             obs_cluster=cluster_for_y,obs_left=left_for_y)
    verify=[0,0]
    scale=sum(ww)*10*SCALE
    def unscale(seq):
        return np.asarray([q/scale for q in seq])
    for arm in (('M3','One3') if n==3 else ('M2',)):
        sel,gain,first,last,blocked,entered,flips,visits,close=solve(
            edges,values,exclude=exclude if arm=='One3' else None)
        terms=np.asarray(entered,dtype=np.int16).reshape(-1,30)
        if check:
            a,b=scipy_oracle(edges,sel,terms,Y)
            verify[0]+=a;verify[1]+=b
        if arm=='M3':
            order=sorted(range(len(X)),key=lambda i:(-first[i],i))
            keep=[]
            for i in order:
                if first[i]<=0:
                    continue
                if all(X[i,0]!=X[j,0] or iou(X[i,1:],X[j,1:])<=.90 for j in keep):
                    keep.append(i)
            out['Static3']=np.array(keep,np.int16)
        out['first']=unscale(first)
        out[arm]=dict(selected=np.asarray(sel,np.int16),gain=unscale(gain),
                      last=unscale(last),blocked=np.asarray(blocked),closure_rank=np.array(close,np.int16),
                      entered=terms,flips=flips,visits=visits,
                      empty_order=np.asarray([sel[j] for j in sorted(range(len(sel)),key=lambda j:(-first[sel[j]],sel[j]))],np.int16))
    return out,len(sparse_pairs),sum(t[2] for t in sparse_pairs),verify,err

def run():
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and len(os.sched_getaffinity(0))==1
    assert all(k['num_threads']==1 for k in threadpool_info())
    assert Path(C.__file__).resolve()==FILES['trace'][0].resolve()
    for name,(path,h) in FILES.items():
        assert C.sha(path)==h,name
    with np.load(FILES['order'][0],allow_pickle=False) as order:
        names=order['stems'].tolist()   # load only the unlabelled image order
    assert len(names)==len(set(names))==700 and set(names)==set((RUN/'c3r-20261214a/B.txt').read_text().splitlines())
    streams=[]; counts={}
    for src in 'FRD':
        rows,counts[src]=load(src,names)
        streams.append(rows)
    write('lineage.json',dict(spec=SPEC,code=os.environ['FROZEN_SHA'],inputs={
        k:[str(p),h] for k,(p,h) in FILES.items()},counts=counts))
    # Separate JIT start; no real frames are decoded twice.
    sparse(np.zeros((1,5)),np.zeros((1,8)),TS)
    cpu0=cpu_total(); wall0=time.monotonic()
    note('input + cold JIT',cpu0)
    pilot_edges=np.zeros((2,2),np.int64); checks=np.zeros(2,np.int64)
    reroute=dict(M3=0,M2=0,One3=0); maxerr=0.
    with (OUT/'sealed.pkl').open('xb') as f:
        for i,s in enumerate(names):
            per=[a[s] for a in streams]
            frame={}
            for n in (3,2):
                z,edges,weighted,audit,err=decode(per[-n:],i<32)
                frame[n]=z
                for k in reroute:
                    if k in z: reroute[k]+=z[k]['flips']
                if i<32:
                    pilot_edges[3-n]+=[edges,weighted];checks+=audit
                    maxerr=max(maxerr,err)
            pickle.dump((s,frame),f,protocol=5)
            assert f.tell()<int(.40*2**30)
            if i==31:
                f.flush(); os.fsync(f.fileno())
                used=cpu_total()-cpu0; elapsed=time.monotonic()-wall0
                pilot_bytes=f.tell()
                # Only sparse pair/threshold counts for unseen workload sizing;
                # no WBF, selection, labels, reference AP or tuning on these.
                rest=np.zeros((2,2),np.int64)
                for stem in names[32:]:
                    for n in (3,2):
                        x,y=inputs([a[stem] for a in streams[-n:]])
                        e=sparse(x,y,TS)
                        rest[3-n]+=[len(e),sum(row[2] for row in e)]
                factor=max((700-32)/32, float((rest/pilot_edges).max()))
                # Historical S-PAIR 76 CPU s, K1-a 45 s. Reserve 210 s
                # for the GT ledger, E05, 896 resamples and asset seals.
                cpu=cpu_total(); wall=time.monotonic()-float(os.environ['T0'])
                proj_cpu=cpu+1.2*(factor*used+210)
                proj_wall=wall+1.2*(factor*elapsed+240)
                disk=pilot_bytes*(1+1.2*factor)+170*2**20
                ok=proj_cpu<1170 and proj_wall<1470 and disk<int(.59*2**30)
                write('admission.json',dict(pass32=ok,stems=names[:32],cold_cpu_s=cpu0,
                  pilot_cpu_s=used,pilot_wall_s=elapsed,pilot_edges=pilot_edges,rest_edges=rest,
                  scipy_prefix_checks=checks[0],indirect_gains_over_local_max=checks[1],
                  max_WBF_err=maxerr,pilot_bytes=pilot_bytes,projected_bytes=disk,
                  forecast_cpu_s=proj_cpu,forecast_wall_s=proj_wall,ratio=factor,
                  pilot_flips=reroute,spent_cpu_s=cpu,spent_wall_s=wall,safety=1.2))
                note('32 label-free admission',ok,checks,proj_cpu,proj_wall,disk)
                if not ok:
                    raise SystemExit(32)
            if (i+1)%100==0:
                note('decoded',i+1,reroute,f.tell())
    out=OUT/'sealed.pkl'
    write('seal.json',dict(images=700,path=str(out),sha=C.sha(out),bytes=out.stat().st_size,
                           reroutes=reroute,code=os.environ['FROZEN_SHA'],cpu_s=cpu_total()))
    note('outputs sealed')

if __name__=='__main__':
    run()
