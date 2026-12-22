"""TX, one idle-priority CPU. Match sealed native rows to GT for NEW intersections only.
Never run a detector, train, refit, compose, or recompute AP. All final winners are archived.
"""
from pathlib import Path
import collections, gzip, hashlib, json, time, resource, os
import numpy as np
import e05_competition_eval as E
assert os.environ['CUDA_VISIBLE_DEVICES']==''
X=Path('runs/research')
D=Path.home()/'.local/share/mmd-q-ssd-20261221'
M=X/'astra-mask-vanilla-extend-prep-20261221a/E5/score'
F=D/'truncation-1222'
L=X/'astra-r7-hqa-dla-cpu-20261220a'
DL=X/'astra-r7-dla-s4-lp8-paired-20261220a-temp-off-r1'
pools=['P2E2','P13E2']
def read(p):
    with (gzip.open(p,'rt') if p.suffix=='.gz' else p.open()) as f:return json.load(f)
p=X/'dot62-blank-search-20261221/mature-ledger.json'
assert hashlib.sha256(p.read_bytes()).hexdigest()=='e2a874cf29fcca6dacbf60ea5ababa9890f15ead22a408250c5a077abee897a6'
g=read(p); idx=collections.defaultdict(list)
for i,r in enumerate(g):
    assert r['i']==len(idx[r['s']])
    idx[r['s']].append(i)
ss=list(idx)
assert (len(g),len(ss))==(4028,600)
scene=read(Path('runs/val/mmd-r4a-scene-reviewed.json'))['scene_groups']
train=read(Path('runs/data/mmd-r11-coco/train.json'))['images']
old={scene[n] for x in train if (n:=Path(x['file_name']).stem) in scene}
novel=np.array([scene[x['s']] not in old for x in g])
assert novel.sum()==925 and len({s for s in ss if scene[s] not in old})==145
def saved(p):
    with np.load(p) as a:
        assert a['stems'].tolist()==ss
        return a['winners']>=0,a['ap'][:,0]
A=np.stack([np.array([r[pool]['wins'] for r in g],bool) for pool in pools])
for j,pool in enumerate(pools):assert np.array_equal(saved(M/(pool+'-A.npz'))[0],A[j])
def duo(paths):
    w,score=zip(*[saved(f) for f in paths]);return np.stack(w),np.stack(score)
null,score0=duo([D/'dot-null-slot-20261222/private'/(p+'-null-scores.npz') for p in pools])
miss=~(A| null).any(0)
th=np.array(E.IOU_THRESHOLDS)
strict=np.array([max(r[p]['any'] for p in pools) for r in g])[:,None]<th
cats=np.array([r['c'] for r in g]);scenes=np.array([r['sc'] for r in g])
xy=[E.Box(E.CLASSES.index(r['c']),tuple(r['bbox'])).xyxy for r in g]
# Native win by image is identical to the per-class E05 greedy sweep: usage never crosses frames.
def native(bank):
    assert set(bank)==set(ss)
    hit=np.zeros((len(g),10),bool); coverage=hit.copy()
    for s,ids in idx.items():
        boxes=E.top_predictions([E.Box(int(k),tuple(row[:4]),float(row[4])) for k,*row in bank[s]])
        for b in boxes:
            order=[(i,E.iou(b.xyxy,xy[i])) for i in ids if cats[i]==E.CLASSES[b.category]]
            order.sort(key=lambda v:-v[1])
            if not order or order[0][1]<.5:continue
            free=np.ones(10,bool)
            for i,u in order:
                if u<.5:break
                ok=th<=u;coverage[i]|=ok
                take=ok & ~hit[i] & free
                hit[i]|=take; free &= ~take
    return hit,coverage
def counts(x):return x.sum(0).tolist()
def detail(x):
    return dict(n=int(x.sum()),scenes=len(set(scenes[x])),new145=int((x&novel).sum()),classes=dict(collections.Counter(cats[x])))
wins={};fin={};cov={};scores={};sizes={}
def collect(name,bank,paths,single=None):
    w,c=native(bank)
    if single is not None:assert np.array_equal(saved(single)[0],w),name
    wins[name]=w;cov[name]=c;fin[name],scores[name]=duo(paths)
    sizes[name]=sum(map(len,bank.values()))
for family,directory,arms in [('freeanchor','formal-e3','T'),('solo','formal-v4','OTS'),('corner','formal-e3','T')]:
    base=F/family;out=base/directory/'out';ck=read(out/'export-complete.json')['checkpoint']
    banks={a:{} for a in arms}
    for s in ss:
        z=read(out/(s+'.json.gz'));w,h=z['size'];assert z['stem']==s and z['checkpoint_sha']==ck
        for a in arms:
            banks[a][s]=[[int(k),(x+xx)/(2*w),(y+yy)/(2*h),(xx-x)/w,(yy-y)/h,v] for k,v,x,y,xx,yy in z['arms'][a]]
    for a in arms:collect(family+a,banks[a],[base/('mature-'+a)/(p+'-scores.npz') for p in pools])
for name,path,a in [('mask',M,'vanilla'),('rp9',D/'dot-rp9-lineage-1222/score','RP'),
                    ('diff',X/'dot62-diffdet-renewal-20261221a/score','last'),
                    ('m2f',X/'dot62-mask2former-native-h600-20261221b/formal/score','M2F')]:
    collect(name,read(path/('single-'+a+'-noGT.json.gz')),[path/(p+'-'+a+'.npz') for p in pools],path/('single-'+a+'.npz'))
    print('verified stored single winner masks',name,file=__import__('sys').stderr)
banks={a:{} for a in ('native_S4','LP8')}
for f in sorted((DL/'candidate-export').glob('chunk-*.json.gz')):
    for r in read(f):
        for a,b in banks.items():
            rows=r['arms'][a]['project_native']
            assert all(x[2]==x[3] for x in rows)
            b[r['stem']]=[x[3:] for x in rows]
for a,b in banks.items():collect(a,b,[L/'dla-corrected-dual'/(p+'-'+a+'-paired.npz') for p in pools])
assert sizes['native_S4']==28643 and sizes['LP8']==27307
assert int((cov['native_S4'][:,5]&~A[:,:,5].any(0)).sum())==66
# Neither current N1 nor N2 is inferred. These are independent historical additions and their SINGLE models.
uncovered=miss & ~wins['freeanchorT'] & ~wins['mask']
unrescued=uncovered & ~(fin['freeanchorT']|fin['mask']).any(0)
out=dict(thresholds=th.tolist(),old_two_A_miss=counts(~A.any(0)),old_two_A_and_null_miss=counts(miss),
         also_parent_native_miss=counts(uncovered),also_parent_final_miss=counts(unrescued),arms={})
for name,w in wins.items():
    f=fin[name];both=f.all(0);old=unrescued & w;change=scores[name][:,0]-score0[:,0]
    out['arms'][name]=dict(rows=sizes[name],native_wins=counts(w),raw_top100_same_class_coverage=counts(cov[name]),
        vs_null_pp=change.tolist(),vs_null_145_pp=(scores[name][:,606]-score0[:,606]).tolist() if scores[name].shape[1]==608 else None,
        final_gains_vs_null=[counts(x) for x in f&~null],final_losses_vs_null=[counts(x) for x in ~f&null],
        final_common_loss_vs_null=counts((~f&null).all(0)),common_loss_with_native_miss=counts((~f&null).all(0)&~w),
        old_A_and_null_miss_native_win=counts(miss&w),old_A_and_null_miss_native_and_final_both=counts(miss&w&both),
        old_A_and_null_miss_native_and_final_both_strict=counts(miss&w&both&strict),
        beyond_parents=counts(old),beyond_parents_final_either=counts(old&f.any(0)),beyond_parents_final_both=counts(old&both),
        beyond_parents_final_both_strict=counts(old&both&strict),beyond_parents_final_both_novel=counts(old&both&novel[:,None]),
        beyond_parents_unique_gt=detail(old.any(1)),beyond_parents_final_both_unique_gt=detail((old&both).any(1)),
        beyond_parents_strict_both_unique_gt=detail((old&both&strict).any(1)))
print(json.dumps(out,indent=1,allow_nan=False))
