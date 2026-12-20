"""Read-only join of official mature-A E05 winner ledgers. Counts are not a joint replay."""
import csv, hashlib, itertools, json, sys
from pathlib import Path

import numpy as np

X=Path('runs/research')
archive=X/'astra-fusion-round3-a-20261219a-r1'
yolo=X/'astra-r7-yolo26m-paired-e20-e40-mature-a-s0-20261220a'
guided=X/'astra-r7-guided-c2-cpu-score-20261220a'
hd=X/'astra-r7-hqa-dla-cpu-20261220a'
truth='3594c504c0e639baf0ffa68aa3a1f0462392aa50733d4341759e8c129a2cc42d'
iou=np.arange(50,100,5)/100
ah={'P13E2':'bef9ea7f82af5c50ad1a2e30e10ed0b1cd837a30c073805bf71b015291d994cd',
    'P2E2':'a471bfec85dddadcd447ff63d56962e891352be110ac2434679a4dca09be9d95'}
def pin(p,h):
    assert hashlib.sha256(p.read_bytes()).hexdigest()==h,(p,h)
    return p
def read(d,h): return json.loads(pin(d/'complete.json',h).read_text())
def load(p,h):
    with np.load(pin(p,h),allow_pickle=False) as z:
        keys=set(z.files)
        s=z['stems'].tolist()
        assert 'winners' in keys and len(s)==len(set(s))==600 and z['winners'].shape==(4028,10)
        return s,z['winners']>=0
g=read(guided,'f7f81f8c4347ff146ce76b921b6ae8a7ff23ee55ab817ca615f5c8cd38bb929c')
y=read(yolo,'2b84877d66ce9fddad03d6746a4c68294ba30cab93a6c5ff5cacf8aa996cf311')
for d in y,g:
    assert d['append_weight']==2 and not d['test1000']
pin(Path('runs/val/mmd-r9b/joint-v1/truth.json.gz'),truth)
w=csv.writer(sys.stdout, lineterminator="\n")
w.writerow(['pool','iou','comparison','arm','other_arm','A_missed_gt','new_one_or_union','new_intersection','A_lost_one_or_union','A_lost_intersection','new_exclusive_among_selected'])
for pool in 'P13E2','P2E2':
    stems,a=load(archive/(pool+'-paired.npz'),ah[pool])
    def go(d,f,h):
        st,z=load(d/f,h);assert st==stems,(d,f)
        return z
    for loc,d in ((yolo,y),(guided,g)):
        f=pool+'-A.npz'
        assert np.array_equal(go(loc,f,d['paired_assets'][f]),a)
    mats={}
    for arm,loc,d,key in [('YOLO_E40_P2',yolo,y,'p2_e40'),('YOLO_E40_STOCK',yolo,y,'stock_e40'),('GUIDED_HARD',guided,g,'hard')]:
        f=f'{pool}-{key}.npz'
        mats[arm]=go(loc,f,d['paired_assets'][f])
    # Only actual P13 official winner files exist for DLA and HQA.
    if pool=='P13E2':
        for arm,f,h,point,ph in [
            ('DLA_NATIVE','dla-dual/P13E2-native_S4-paired.npz','110b9edd7aa585218988e1cf185e2ed19f012414cbf6f0233903812bd1a557f0','dla-dual-point-complete.json','f2512d65cac6442daf1d0abf24f08b06c16d9606113573e97bd3a339842d4c48'),
            ('HQA_HARD_ZERO_DOSE','hqa-dual/P13E2-HARD-id-hflip-paired.npz','1edbd566116d45b57cd6d85316016249590777d45d80331259ebbec0e6765f8d','hqa-dual-point-complete.json','251941873099c4b069c7de20191a12395779dfea6979e00a44f88981dd32e474'),
        ]:
            pin(hd/point,ph)
            mats[arm]=go(hd,f,h)
    novelty={k:m&~a for k,m in mats.items()}
    loss={k:a&~m for k,m in mats.items()}
    for i,t in enumerate(iou):
        missing=int((~a[:,i]).sum())
        new=np.stack(list(novelty.values()))[:,:,i];lost=np.stack(list(loss.values()))[:,:,i]
        # HQA is shown as a numeric zero-treatment comparator, excluded from family union.
        elig=[ix for ix,k in enumerate(mats) if k!='HQA_HARD_ZERO_DOSE']
        count=new[elig].sum(0)
        for x,k in enumerate(mats):
            nl=new[x]& (count==1) if x in elig else np.zeros(4028,dtype=bool)
            w.writerow([pool,f'{t:.2f}','individual',k,'',missing,int(new[x].sum()),'',int(lost[x].sum()),'',int(nl.sum()) if x in elig else ''])
        for x,j in itertools.combinations(elig,2):
            w.writerow([pool,f'{t:.2f}','pair',list(mats)[x],list(mats)[j],missing,int((new[x]|new[j]).sum()),int((new[x]&new[j]).sum()),int((lost[x]|lost[j]).sum()),int((lost[x]&lost[j]).sum()),''])
        w.writerow([pool,f'{t:.2f}','union',';'.join(list(mats)[i] for i in elig),'',missing,int((count>0).sum()),'',int(lost[elig].any(0).sum()),'',''])
