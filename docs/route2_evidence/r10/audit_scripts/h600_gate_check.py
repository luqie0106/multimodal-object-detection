from pathlib import Path
from math import ceil
from PIL import Image

MAN = Path(r"D:\multimodal-object-detection\.e02-split\multimodal_val_30.txt")
DATA = Path(r"D:\mmd-data")
VIS, LAB = DATA/"visible", DATA/"labels"

def positions(L,t,ov):
    step=t*(1-ov)
    if L<=t: return [0]
    n=ceil((L-t)/step)+1
    raw=[round(i*step) for i in range(n)]
    raw[-1]=L-t
    return raw

stems = [Path(line.strip().replace("\\","/")).name for line in MAN.read_text().splitlines() if line.strip()]
stems = [s for s in stems if s]
assert len(stems)==600

small_area = small_short = total = 0
small_area_in = small_short_in = 0
shapes = {}
fwd_768 = fwd_640 = 0
for stem in stems:
    img = VIS/stem
    if not img.exists():
        img = None
    assert img is not None, stem
    with Image.open(img) as im: W,H=im.size
    shapes[(W,H)] = shapes.get((W,H),0)+1
    t768 = positions(W,768,0.2), positions(H,768,0.2)
    t640 = positions(W,640,0.2), positions(H,640,0.2)
    fwd_768 += len(t768[0])*len(t768[1])
    fwd_640 += len(t640[0])*len(t640[1])
    lab = LAB/(img.stem+".txt")
    for line in lab.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip(): continue
        c,cx,cy,w,h=line.split()
        wpx,hpx=float(w)*W,float(h)*H
        area=wpx*hpx
        short=min(wpx,hpx)
        total+=1
        a_flag = area<1024
        s_flag = short<32
        if a_flag: small_area+=1
        if s_flag: small_short+=1
        px,py=float(cx)*W,float(cy)*H
        if a_flag and any(x<=px<=x+768 and y<=py<=y+768 for x in t768[0] for y in t768[1]):
            small_area_in+=1
        if s_flag and any(x<=px<=x+640 and y<=py<=y+640 for x in t640[0] for y in t640[1]):
            small_short_in+=1

print(f"H600 images={len(stems)} shapes={shapes}")
print(f"total boxes={total}")
print(f"area-small: {small_area} ({small_area/total*100:.2f}%) center-in-tile: {small_area_in} ({small_area_in/total*100:.2f}%) gate=10%")
print(f"short-small: {small_short} ({small_short/total*100:.2f}%) center-in-tile: {small_short_in} ({small_short_in/total*100:.2f}%) gate=20%")
print(f"total forwards A1(768)={fwd_768}, A2(640)={fwd_640}")
print(f"4-arm estimate: A0=600 A1={fwd_768} A2={fwd_640} A3=600 total={600+fwd_768+fwd_640+600}")
