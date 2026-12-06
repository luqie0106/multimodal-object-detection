from pathlib import Path
from math import ceil
from PIL import Image

ROOT = Path(r"D:\mmd-data")
VIS = ROOT / "visible"
LAB = ROOT / "labels"

def positions(L,t,ov):
    step = t*(1-ov)
    if L <= t: return [0]
    n = ceil((L-t)/step)+1
    raw = [round(i*step) for i in range(n)]
    raw[-1] = L-t
    return raw

for t in (640,768,1024):
    ov = 0.20
    total = small_total = 0
    center_covered = small_center = 0
    fully_inside = small_full = 0
    for img_path in sorted(VIS.glob("*.png")):
        lab = LAB/(img_path.stem+".txt")
        with Image.open(img_path) as im: W,H = im.size
        xs = positions(W,t,ov); ys = positions(H,t,ov)
        tiles = [(x,y,x+t,y+t) for x in xs for y in ys]
        for line in lab.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip(): continue
            c,cx,cy,w,h = line.split()
            cx,cy,w,h = map(float,(cx,cy,w,h))
            px,py,pw,ph = cx*W,cy*H,w*W,h*H
            x1,y1,x2,y2 = px-pw/2,py-ph/2,px+pw/2,py+ph/2
            area = pw*ph
            is_small = area < 1024
            total += 1
            if is_small: small_total += 1
            cc = any(tx1 <= px <= tx2 and ty1 <= py <= ty2 for tx1,ty1,tx2,ty2 in tiles)
            fi = any(tx1 <= x1 and ty1 <= y1 and x2 <= tx2 and y2 <= ty2 for tx1,ty1,tx2,ty2 in tiles)
            if cc: center_covered += 1
            if fi: fully_inside += 1
            if is_small and cc: small_center += 1
            if is_small and fi: small_full += 1
    print(f"tile={t} ov=20% tiles/img={len(tiles)}")
    print(f"  all boxes: center-covered {center_covered/total*100:.2f}%  fully-inside {fully_inside/total*100:.2f}%  cut-by-boundary {100-fully_inside/total*100:.2f}%")
    print(f"  small(area): center-covered {small_center/small_total*100:.2f}%  fully-inside {small_full/small_total*100:.2f}%")
