"""Join RF2's actual scores, winner IDs and final cluster IDs. No forward or AP sweep."""
import sys, time
from pathlib import Path
from collections import Counter,defaultdict
from types import SimpleNamespace
import numpy as np
import audit as a
from audit import source,RF,P,E,Box,iou,nms,T,top_predictions,trace
a.wall=time.monotonic();a.cpu=time.process_time()
a.local,a.remote,a.out=map(Path,sys.argv[1:4])
sys.path.insert(0,str(Path(sys.argv[4]).resolve()))
import s_pair as pair

def read(k):
    return P.read(source(RF+k+'.json.gz'))

def signature(cluster):
    return {tuple(z) for _,_,ids in cluster for z in ids}

def prepare(rows,lab):
    ids={id(b):i for i,b in enumerate(rows)}
    return [(b,((lab,ids[id(b)]),)) for b in nms([b for b in rows if b.confidence>=.001],.70)]

def overlap(b,y):
    return iou(b.xyxy,y.xyxy) if b.category==y.category else 0.

def at(b,xy):
    x=a.box(b,xy)
    return x if a.valid_box(x) else a.box(b,np.minimum(xy,1.))

def main():
    doc=P.read(source('runs/research/c3r-20261214a/B.json'))
    im={r['id']:r for r in doc['images']}
    ix={Path(r['file_name']).stem:j for j,r in enumerate(im.values())}
    ys=defaultdict(list)
    for r in doc['annotations']:
        d=im[r['image_id']];w,h=d['width'],d['height'];x,y,u,v=r['bbox']
        ys[Path(d['file_name']).stem].append(Box(r['category_id'],((x+u/2)/w,(y+v/2)/h,u/w,v/h)))
    actual=read('predictions')
    pred={k:E.unpack(actual.pop(k)) for k in ('P0','R01','P01')}
    del actual
    clusters=read('cluster_origins')
    data=read('winning_gt')
    rec=P.read(source(RF+'base.json'))['sources']
    rec['R1']=[RF+'A/B.json.gz','e14f04135ac548de558c494e4b9dbda4af247319680f76cf7b5b0abdb8f82c47']
    banks={}
    for k,(path,sha) in rec.items():
        d=P.read(source(path.split('/projects/mmd/')[-1],sha))
        banks[k]=E.unpack(d.get('rows',d))
        del d
    cfg=SimpleNamespace(c=SimpleNamespace(nms=nms,box_at=at))
    events=defaultdict(list)
    for t in T:
        win={k:{(s,i):j for s,i,j in v[str(t)]['winner']} for k,v in data.items()}
        for s,i in sorted(win['R01'].keys()-win['R0'].keys()-win['P0'].keys()):
            events[s].append(('gain',i,t,win['R01'][s,i],win['P01'].get((s,i),-1)))
        for s,i in sorted(win['P0'].keys()-win['P01'].keys()):
            events[s].append(('damage',i,t,win['P0'][s,i],-1))
    rows=[];counts=Counter();by_t=defaultdict(Counter);verify=Counter()
    for s,ev in events.items():
        after=pred['P01'][s]
        sig=[signature(c) for c in clusters[s]['P01']]
        assert len(after)==len(sig)
        inputs={k:prepare(b[s],k) for k,b in banks.items()}
        f,d=inputs['F'],inputs['D']
        r,_=pair.fused(cfg,inputs['R0'],inputs['R1'])
        ordered=sorted(r,key=lambda z:-z[0].confidence)
        same=([b for b,_ in ordered[:100]]==pred['R01'][s])
        verify['RF01_equal_images' if same else 'RF01_unresolved_images']+=1
        replay=None
        for kind,i,t,j,z in ev:
            target=ys[s][i]
            if kind=='gain' and any(overlap(b,target)>=t for b,_ in f+d): continue
            b=pred['R01' if kind=='gain' else 'P0'][s][j]
            assert overlap(b,target)>=t
            before=overlap(b,target)
            best=max((overlap(q,target) for q in after),default=0)
            origin=set(ordered[j][1]) if kind=='gain' and same else (
                signature(clusters[s]['P0'][j]) if kind=='damage' else set())
            full=[k for k,v in enumerate(sig) if origin and origin<=v]
            part=[k for k,v in enumerate(sig) if origin&v]
            dest=full[0] if len(full)==1 else -1
            child=overlap(after[dest],target) if dest>=0 else None
            if z>=0:
                label='realized_same' if z in full else 'realized_other'
            elif best>=t:
                label='covered_unmatched'
            elif dest>=0:
                label='geometry_in_seat'
            elif part:
                label='partial_lineage'
            elif not origin:
                label='unknown'
            elif kind=='damage':
                label='no_origin_in_seats'
            else:
                # Only when no retained cluster contains the RF slot: recover the actual cut competition.
                if replay is None:
                    fused,ms=trace([[v for v,_ in g] for g in (f,r,d)],np.array([2.,4.,4.]))
                    equal=Counter(fused[:100])==Counter(after)
                    if equal and fused[:100]!=after:verify['order_only']+=1
                    if not equal:verify['different_set_rows']+=sum((Counter(after)-Counter(fused[:100])).values())
                    replay=(fused,ms,equal)
                    verify['tail_exact' if replay[2] else 'tail_uncertain']+=1
                fused,ms,equal=replay
                sought=pair.coord_key(b,4)
                loc=[k for k,group in enumerate(ms) if any(q[3]==1 and (int(q[0]),q[1],*q[4:])==sought for q in group)]
                if equal and len(loc)==1 and loc[0]>=100:
                    dest=loc[0];child=overlap(fused[dest],target)
                    label='cut_only' if child>=t else 'cut_and_geometry'
                else:label='unknown'
            tied=None
            if label.startswith('cut_'):
                tied=fused[dest].confidence==after[-1].confidence
                verify['cut_equal_score' if tied else 'cut_lower_score']+=1
            reason=kind+'/'+label
            counts[reason]+=1;by_t[str(t)][reason]+=1
            rows.append([ix[s],i,int(round(t*100)),kind,j,z,dest,before,child,best,label,len(origin),
                         any(k=='R1' for k,n in origin),len(part),tied])
    assert sum(v for k,v in counts.items() if k.startswith('gain/'))==458
    assert sum(v for k,v in counts.items() if k.startswith('damage/'))==527
    assert sum(v for k,v in counts.items() if 'realized' in k)==148
    a.compress('rf_events.json.gz',dict(fields='image gt threshold kind old_rank final_winner linked_rank before_iou linked_iou best_final_iou outcome origin_count includes_R1 overlapping_seats tied_cutoff'.split(),rows=rows))
    a.save('rf_flow.json',dict(counts=counts,by_iou=by_t,checks=verify,assets=a.assets,pair_code=P.sha(pair.__file__),resources=a.resources()))
    print(counts,verify,a.resources())

if __name__=='__main__':main()
