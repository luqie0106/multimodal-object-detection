"""Train1400 crop proposals only. Count resolved short sides and cut labels without training."""
import json,sys,math
from pathlib import Path
from collections import Counter,defaultdict
data=json.loads(Path(sys.argv[1]).read_text())
labels=defaultdict(list)
for x in data['annotations']:
    labels[x['image_id']].append(x['bbox'])
def candidates(im):
    W,H=im['width'],im['height']
    w,h=math.ceil(.625*W),math.ceil(.625*H)
    for l,t in [(0,0),(W-w,0),(0,H-h),(W-w,H-h)]:
        counts=Counter()
        crop=[]
        for x,y,bw,bh in labels[im['id']]:
            a,b=max(l,x),max(t,y)
            c,d=min(l+w,x+bw),min(t+h,y+bh)
            if c<=a or d<=b: continue
            fraction=(c-a)*(d-b)/(bw*bh)
            if fraction<.999:
                counts['partial']+=1
            if fraction<.1:
                counts['sliver']+=1
                continue
            short=1024*min(bw/W,bh/H)
            if fraction>=.999 and short<32:
                counts['intact_small']+=1
                if 1024*min(bw/w,bh/h)>=32: counts['cross32']+=1
            counts['kept']+=1
            crop.append([a-l,b-t,c-a,d-b])
        yield (l,t,w,h),counts,crop
def key(item):
    c=item[1]
    return (c['intact_small']-c['partial'],c['intact_small'])
def main():
    total=Counter(); uniform=Counter()
    for im in data['images']:
        if im['width']<=1024:continue
        rows=list(candidates(im))
        chosen=max(rows,key=key)
        if key(chosen)[0]<=0:continue
        total.update(chosen[1]);total['images']+=1
        for _,c,_ in rows:
            for k,v in c.items():uniform[k]+=v/4
    print(json.dumps(dict(eligible_images=total.pop('images'),targeted=total,uniform_same_images=uniform),indent=2))
if __name__=='__main__':main()
