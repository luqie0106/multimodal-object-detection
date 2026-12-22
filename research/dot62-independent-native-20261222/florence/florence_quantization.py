"""Exact token-grid ceiling posthoc on a sealed label ledger, no model or candidate tuning."""
import argparse,hashlib,itertools,json,math,os,random
from pathlib import Path
ROOT=Path.home()/'projects/mmd'
LEDGER=ROOT/'runs/research/dot62-blank-search-20261221/mature-ledger.json'
LABEL_SHA='e2a874cf29fcca6dacbf60ea5ababa9890f15ead22a408250c5a077abee897a6'
FIXED_BINS=1000
IOU=(.50,.55,.60,.65,.70,.75,.80,.85,.90,.95)
ARM=('P2E2','P13E2')
def calc_iou(t,b):
    wh=max(b[2]-b[0],0)*max(b[3]-b[1],0)
    tw=max(t[2]-t[0],0)*max(t[3]-t[1],0)
    ii=max(min(t[2],b[2])-max(t[0],b[0]),0)*max(min(t[3],b[3])-max(t[1],b[1]),0)
    return ii/max(1e-24,wh+tw-ii)
def token_ceiling(corners,bins):
    # Each coordinate lies at bin center. For any fixed other 3 coordinates,
    # moving an edge on either side toward the GT edge cannot lower its IoU.
    # Therefore enumerate only the neighbors on either side of every GT edge.
    def c(z):return (max(0,min(bins-1,z))+.5)/bins
    pairs=[(c(math.floor(x*bins-.5)),c(math.ceil(x*bins-.5))) for x in corners]
    return (max(calc_iou(corners,v) for v in itertools.product(*pairs)),
            calc_iou(corners,tuple(c(math.floor(x*bins)) for x in corners)))
def unit():
    r=random.Random(46)
    for bins in (2,3,4,7):
        b=[v for v in itertools.product(((k+.5)/bins for k in range(bins)),repeat=4) if v[0]<v[2] and v[1]<v[3]]
        for _ in range(100):
            x,y=sorted([r.random(),r.random()]),sorted([r.random(),r.random()])
            a=(x[0],y[0],x[1],y[1])
            m,n=token_ceiling(a,bins)
            assert abs(m-max(calc_iou(a,v) for v in b))<1e-14 and m+1e-14>=n
def quantile(s,p):
    x=(len(s)-1)*p; lo=math.floor(x);hi=math.ceil(x)
    return (1-(x-lo))*s[lo]+(x-lo)*s[hi]
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--self-test',action='store_true')
    p.add_argument('--out',default='quantization-aggregate.json')
    q=p.parse_args();unit()
    if q.self_test:print('EXACT_COMPARE_TO_EXHAUSTIVE_SEARCH_PASS');return
    d=LEDGER.read_bytes();assert hashlib.sha256(d).hexdigest()==LABEL_SHA
    t=json.loads(d)
    assert len(t)==4028 and all(key in x for x in t for key in ('s','i','c','bbox',*ARM))
    outliers=0
    for x in t:
        cx,cy,w,h=x['bbox']
        assert all(math.isfinite(y) and 0<=y<=1 for y in (cx,cy,w,h)) and min(w,h)>0
        xy=(cx-w/2,cy-h/2,cx+w/2,cy+h/2)
        # Original normalized decimal labels may run slightly out of image.
        outliers+=int(any(y<0 or y>1 for y in xy))
        x0,y0,x1,y1=xy=tuple(max(0,min(1,y)) for y in xy)
        x['m'],x['n']=token_ceiling(xy,FIXED_BINS)
        x['area1024']=(x1-x0)*(y1-y0)*1024*576
    def facts(rows):
        if not rows:return dict(n=0)
        m=sorted(x['m'] for x in rows)
        return dict(n=len(rows),any_integer_box_can_reach=[sum(x>=k for x in m) for k in IOU],
                    ordinary_floor_bin_can_reach=[sum(x['n']>=k for x in rows) for k in IOU],
                    ceiling_quantiles=[quantile(m,k) for k in (.025,.25,.5,.75,.975)])
    con=lambda k:all(k in row[a] for row in t for a in ARM)
    assert con('any') and con('wins')
    sets={'all':facts(t),
          'canon_1024x576_area_less_32sq':facts([x for x in t if x['area1024']<1024]),
          'canon_1024x576_area_less_16sq':facts([x for x in t if x['area1024']<256]),
          'canon_1024x576_area_less_8sq':facts([x for x in t if x['area1024']<64]),
          'by_class':{str(c):facts([x for x in t if x['c']==c]) for c in sorted(set(x['c'] for x in t))},
          'joint_mature_final_miss':{f'{i:.2f}':facts([x for x in t if not any(x[a]['wins'][j] for a in ARM)]) for j,i in enumerate(IOU)},
          'joint_raw_no_geometry':{f'{i:.2f}':facts([x for x in t if all(x[a]['any']<i for a in ARM)]) for i in IOU},
         }
    doc=dict(status='EXACT_TOKEN_GRID_GEOMETRIC_CEILING_ONLY',fixed_bins=FIXED_BINS,depth_or_GT_candidate_generation=False,
             exact_model_outputs=0,gpu=False,source_sha256=LABEL_SHA,clip_truth_count=int(outliers),iou=IOU,sets=sets)
    p=Path(q.out);tmp=p.with_name('.'+p.name+'.'+str(os.getpid()))
    with tmp.open('x') as h:json.dump(doc,h,ensure_ascii=False,allow_nan=False);h.flush();os.fsync(h.fileno())
    os.link(tmp,p);tmp.unlink();print(json.dumps(doc,ensure_ascii=False,allow_nan=False))
if __name__=='__main__':main()
