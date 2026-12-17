"""Train1400 only. Adjacent, size-matched object-vs-background probe, scene A -> B."""
from pathlib import Path
import json, random, resource, time
from collections import defaultdict
import numpy as np
from PIL import Image
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
start=time.time()
def sample(split):
    rng=random.Random(1217)
    doc=json.load(open('runs/research/c3r-20261214a/'+split+'.json'))
    labels=defaultdict(list)
    for ann in doc['annotations']:
        labels[ann['image_id']].append(ann['bbox'])
    imgs=rng.sample([i for i in doc['images'] if i['file_name'].endswith('.png')],160)
    data=[]; group=[]; size=[]
    for im in imgs:
        W,H=im['width'],im['height']
        boxes=labels[im['id']]
        pairs=[]
        for x,y,w,h in boxes:
            if min(w,h)<4 or min(x,y)<0 or x+w>W or y+h>H: continue
            offsets=[(-1,0),(1,0),(0,-1),(0,1)]
            rng.shuffle(offsets)
            for dx,dy in offsets:
                u,v=x+dx*1.25*w,y+dy*1.25*h
                if u<0 or v<0 or u+w>W or v+h>H:continue
                if any(min(u+w,a+c)>max(u,a) and min(v+h,b+d)>max(v,b) for a,b,c,d in boxes):continue
                pairs.append(((x,y,x+w,y+h),(u,v,u+w,v+h)))
                break
        if not pairs:continue
        planes=[]
        for m in ['visible','infrared','depth']:
            with Image.open(Path('datasets/Train2000')/m/im['file_name']) as img:
                assert img.size==(W,H)
                if m=='depth':
                    assert img.mode in ('I;16','I')
                    planes.append(img.convert('F'))
                elif m=='visible':planes.extend(img.convert('YCbCr').split())
                else:planes.append(img.convert('L'))
        def features(plane,box):
            z=np.asarray(plane.crop(box).resize((24,24),Image.Resampling.BILINEAR),float)
            y,x=np.gradient(z)
            mag=np.hypot(x,y)
            def cells(z):return z.reshape(4,6,4,6).mean((1,3)).ravel()
            return np.r_[cells((z-z.mean())/(z.std()+1e-6)),cells(mag)/(mag.mean()+1e-6),
                         np.log1p([z.std(),mag.mean()]),(z==0).mean()]
        for a,b in pairs:
            data.append([features(p,a)-features(p,b) for p in planes])
            group.append(im['id'])
            size.append(min((a[2]-a[0])/W,(a[3]-a[1])/H)*1024)
    return np.array(data),np.array(group),np.array(size)
x,ia,_=sample('A')
z,ib,sz=sample('B')
assert not set(ia)&set(ib)
report=dict(sample_per_split=160,pairs=[len(x),len(z)],images_with_pair=[len(set(ia)),len(set(ib))],
            small_pairs=int(sum(sz<32)),methods={})
def summary(s):
    w=np.where(s==0,.5,s>0)
    return dict(pairs=w.mean(),image_mean=np.mean([w[ib==i].mean() for i in set(ib)]),short_lt32=w[sz<32].mean())
for name,cols in [('RGB',[0,1,2]),('IR',[3]),('D',[4]),('RGB_IR',[0,1,2,3]),('RGB_D',[0,1,2,4]),('all',[0,1,2,3,4])]:
    train=x[:,cols].reshape(len(x),-1)
    test=z[:,cols].reshape(len(z),-1)
    scaler=StandardScaler(with_mean=False).fit(train)
    model=Ridge(alpha=len(x)*.1,fit_intercept=False).fit(scaler.transform(train),np.ones(len(x)))
    # Equivalent to fitting both orderings with opposite signs by symmetry of linear least squares
    contrib=(scaler.transform(test)*model.coef_).reshape(len(z),len(cols),-1).sum(-1)
    report['methods'][name]=summary(contrib.sum(1))
    if len(cols)>3:
        # preserve same-image backgrounds and all token magnitudes, randomize pair orientation of extra sensors
        rng=np.random.default_rng(1217)
        sim=contrib[:,:3].sum(1)[:,None]+contrib[:,3:].sum(1)[:,None]*rng.choice([-1,1],size=(len(z),64))
        report['methods'][name]['scrambled_pair_order']=(sim>0).mean()
report.update(seconds=time.time()-start,maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
print(json.dumps(report,indent=2))
