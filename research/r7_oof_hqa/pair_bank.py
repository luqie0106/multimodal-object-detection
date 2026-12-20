from pathlib import Path
from collections import Counter, defaultdict
import gzip,math,hashlib,json,os,sys,time
import numpy as np
PINS = {
    'A': ('runs/research/c3r-20261214a/A.json','69f8802e854f4fb58b7cc062e6b04bbb57aa93d2f27dcb5d9896e55c9f661665'),
    'B': ('runs/research/c3r-20261214a/B.json','3a5e334c61ebf374c2dd00e3213503171b71564f71c5ac66ea538074ce12a34a'),
    'S': ('runs/val/mmd-r4a-scene-reviewed.json','2f81b0167c74afae5fb2ae193dafdd32b49ffa26d9dcd754158fdb5207e9deb2'),
    'F': ('runs/research/r19-lf-e0-20261215a/inputs/B.json','75abddeb667e48ec0f2065b59aae091b17f530c2e5cbe535092d7d3c433f0ddc'),
    'R': ('runs/research/r20-lgf-20261215a/R/B.json.gz','a302bed6aabf1ddbc8f37e049430acd7bcfe398435ab6129f07fc2177f4c84c7'),
    'D': ('runs/research/r20-lgf-20261215a/D/B.json.gz','51e15e9dd2259de5e5b1b3ad8bacc86d9e7fd43e44a0dd38436a89a252db9cb0'),
}
CLASSES=("person","boat","animal","seat","sign","bicycle","car","ball","light","garbage can","uav","tricycle")
def load(path):
    p=Path(path); return json.loads(gzip.decompress(p.read_bytes()) if p.name.endswith(".gz") else p.read_bytes())
def pin(k):
    p,x=PINS[k]; b=Path(p).read_bytes()
    assert hashlib.sha256(b).hexdigest()==x,k
    return json.loads(gzip.decompress(b) if p.endswith(".gz") else b)
def extent(a):
    return np.concatenate([a[:,:2]-a[:,2:]/2,a[:,:2]+a[:,2:]/2],axis=1)
def area(x):return ((x[:,2:]-x[:,:2]).clip(0.)).prod(1)
def inter(x,y):
    return (np.minimum(x[:,None,2:],y[None,:,2:])-np.maximum(x[:,None,:2],y[None,:,:2])).clip(0.).prod(2)
def iou(x,y):
    ix=inter(x,y)
    return ix/(area(x)[:,None]+area(y)[None,:]-ix).clip(1.e-15)
def pool(c):return (Path(c['file_name']).stem,c['width'],c['height'])
def obj(a, id2im):return (id2im[a['image_id']][0],a['category_id'],tuple(a['bbox']),a['iscrowd'])
def exact_cover():
    t0=time.monotonic()
    a=pin('A');b=pin('B');s=pin('S')['scene_groups']
    full=load('runs/data/mmd-r11-coco/train.json')
    h={Path(x.strip()).stem for x in Path('.e02-split/multimodal_val_30.txt').read_text().splitlines() if x.strip()}
    assert len(h)==600 # held-out stem list only; do not open labels/images
    ids={k:{d['id']:pool(d) for d in p['images']} for k,p in [('A',a),('B',b),('T',full)]}
    st={k:{x[0] for x in v.values()} for k,v in ids.items()}
    assert tuple(map(len,[st['A'],st['B'],st['T']]))==(700,700,1400)
    assert st['A'].isdisjoint(st['B']) and st['T']==st['A']|st['B'] and st['T'].isdisjoint(h)
    assert {s[k] for k in st['A']}.isdisjoint({s[k] for k in st['B']})
    assert set(ids['A'].values())|set(ids['B'].values())==set(ids['T'].values())
    assert all(tuple(d['name'] for d in p['categories'])==CLASSES for p in [a,b,full])
    assert Counter(obj(x,ids['A']) for x in a['annotations'])+Counter(obj(x,ids['B']) for x in b['annotations'])==Counter(obj(x,ids['T']) for x in full['annotations'])
    tagged=defaultdict(list);banks={}
    for q in b['annotations']:tagged[q['image_id']].append(q)
    for k in 'FRD':
        z=pin(k);bank=z['rows'] if k=='F' else z
        assert set(bank)==st['B']
        banks[k]=bank
    cnt=Counter();gs={}; images=defaultdict(set); scenes=defaultdict(set);binhist=defaultdict(Counter)
    percls=defaultdict(Counter); pairs=[]; pair_scenes=set(); pair_counts=Counter()
    for uid,(stem,W,H) in ids['B'].items():
        gt=tagged[uid]
        for k,z in banks.items():
            q=np.asarray(z[stem],dtype=np.float64)
            assert q.ndim==2 and q.shape[1]==6 and 0<len(q)<=300 and np.isfinite(q).all() and np.all((q[:,0]>=0)&(q[:,0]<12)&(q[:,0]==np.floor(q[:,0]))) and np.all(q[:,3:5]>=0) and np.all((q[:,5]>=0)&(q[:,5]<=1)),(k,stem)
        if not gt:continue
        g=np.asarray([x['bbox'] for x in gt],dtype=np.float64);g[:,2:]+=g[:,:2];g/=np.asarray((W,H,W,H))
        labels=np.asarray([x['category_id'] for x in gt]);assert np.all((0<=labels)&(labels<12))
        D=np.zeros((len(g),3),dtype=np.float64)
        for k,z in enumerate(banks.values()):
            q=np.asarray(z[stem],dtype=np.float64);q=q[(q[:,5]>=.001)&(q[:,3]>0)&(q[:,4]>0)]
            if len(q):
                mi=iou(g,extent(q[:,1:5]))*(labels[:,None]==q[None,:,0])
                D[:,k]=mi.max(1)
        N=iou(g,g);np.fill_diagonal(N,0.)
        B=D.max(1)
        matched=defaultdict(lambda:([],[]))
        for i,gt_i in enumerate(gt):
            if gt_i['iscrowd']:continue 
            scale=1024.0*math.sqrt(area(g)[i]);crowd=bool(N[i].max()>=.10)
            scale_group=int(np.searchsorted([16.,32.,64.,128.],scale,side='right'))
            stratum=(int(labels[i]),scale_group,crowd)
            tags=['all']
            tags+=['RAW_MISS_50' if B[i]<.50 else 'SHARED_MISS_75_RAW_SUPPORT_50' if B[i]<.75 else 'COVERED_75']
            if B[i]>=.50:
                matched[stratum][int(B[i]>=.75)].append(gt_i['id'])
            if D[i,0]<.75 and max(D[i,1:])>=.75:tags+=['F_ONLY_MISS_75_PEER_COVERED']
            for g0 in tags:
                cnt[g0]+=1; images[g0].add(stem); scenes[g0].add(s[stem]);binhist[g0][stratum]+=1;percls[g0][CLASSES[labels[i]]]+=1
        eligible=[]
        for (klass,scale,crowd),(hh,ee) in matched.items():
            for hid in hh:
                for eid in ee:
                    key=hashlib.sha256(f'RQ7-HQA-20261220-v1/{stem}/{hid}/{eid}'.encode()).hexdigest()
                    eligible.append((key,int(hid),int(eid),int(klass),int(scale),bool(crowd)))
        if eligible:
            _,hid,eid,k,sz,cr=min(eligible)
            pairs.append((stem,int(uid),hid,eid,k,sz,cr));pair_counts[CLASSES[k]]+=1;pair_scenes.add(s[stem])
    assert cnt['all']==5296 and len({x[0] for x in pairs})==len(pairs)
    hard='SHARED_MISS_75_RAW_SUPPORT_50';easy='COVERED_75'
    report=dict(outcome='TRAIN1400_SCOPE_AND_B700_NATIVE_SUPPORT_VERIFIED',
        a_images=len(st['A']),b_images=len(st['B']),a_scenes=len({s[k] for k in st['A']}),b_scenes=len({s[k] for k in st['B']}),
        train_heldout_stems_intersection=0, counts={k:dict(gt=v,images=len(images[k]),scenes=len(scenes[k]),by_class=percls[k]) for k,v in cnt.items()},
        largest_possible_1_to_1_placebo_pairs_same_class_scale_crowd_gt_only=sum(min(v,binhist[easy][k]) for k,v in binhist[hard].items()),
        scope_notes=['B700 only was held outside the three base detectors; A has no reverse archive verified',
                    'coverage only: exact same-class raw .001 eligible Top300 pre-NMS; not one-to-one matches, AP or an outcome prediction',
                    'placebo count only marginal upper bound before scene/image or fixed budget schedule constraints; no protocol/arm selected by this audit',
                    'H600 used only trusted heldout stems to check disjointness; no image, label or prediction'],
        sha256_pins={k:x[1] for k,x in PINS.items()}, elapsed_s=time.monotonic()-t0)
    serial=json.dumps(sorted(pairs),ensure_ascii=False,separators=(',',':')).encode()
    report['exact_same_image_placebo']=dict(images=len(pairs), scenes=len(pair_scenes),per_arm_marked_ids=len(pairs),by_class=pair_counts,pair_table_content_sha256=hashlib.sha256(serial).hexdigest(),keys=['stem','official_image_id','hard_annotation_id','control_annotation_id','category','size_bin','overlap_bin'],seed='RQ7-HQA-20261220-v1',status='PAIR_QUOTA_VERIFIED_NOT_TRAINING')
    return report,tuple(sorted(pairs))

def main():
    print(json.dumps(exact_cover()[0],indent=2,sort_keys=True,allow_nan=False))

if __name__=='__main__': main()
