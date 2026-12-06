from pathlib import Path
from collections import Counter, defaultdict
from PIL import Image

ROOT = Path(r"D:\mmd-data")
VIS = ROOT / "visible"
LAB = ROOT / "labels"
CLASSES = ("person","boat","animal","seat","sign","bicycle","car","ball",
           "light","garbage can","uav","tricycle")

buckets = [("<16",0,16),("16-32",16,32),("32-64",32,64),("64-96",64,96),(">96",96,10**9)]
def bucket(v):
    for name,lo,hi in buckets:
        if lo <= v < hi:
            return name
    return ">96"

n_img = 0
n_box = 0
shape_counter = Counter()
bucket_counter = Counter()
cls_bucket = defaultdict(Counter)
cls_total = Counter()
small_boxes = 0
under5_after_1024 = 0
uav_small = 0
uav_total = 0
person_small = 0
img_with_small = 0
exact_18ish = 0

for img_path in sorted(VIS.glob("*")):
    if img_path.suffix.lower() not in (".jpg",".png"):
        continue
    lab_path = LAB / (img_path.stem + ".txt")
    with Image.open(img_path) as im:
        W,H = im.size
    n_img += 1
    shape_counter[(W,H)] += 1
    has_small = False
    if not lab_path.exists():
        continue
    for line in lab_path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        c,x,y,w,h = line.split()
        c = int(c)
        w_px = float(w)*W
        h_px = float(h)*H
        short = min(w_px,h_px)
        n_box += 1
        b = bucket(short)
        bucket_counter[b] += 1
        cls_bucket[c][b] += 1
        cls_total[c] += 1
        if short < 32:
            small_boxes += 1
            has_small = True
        scale = 1024/max(W,H)
        if short*scale < 5:
            under5_after_1024 += 1
        if c == 10:
            uav_total += 1
            if short < 32: uav_small += 1
        if c == 0 and short < 32:
            person_small += 1
    if has_small: img_with_small += 1

print(f"images={n_img} boxes={n_box}")
print("\n-- image shapes --")
for shape,cnt in shape_counter.most_common():
    print(shape, cnt, f"{cnt/n_img*100:.2f}%")
print("\n-- short-edge buckets (native px) --")
for name,_,_ in buckets:
    cnt = bucket_counter[name]
    print(f"{name:>6}: {cnt:6d} {cnt/n_box*100:6.2f}%")
print(f"\nsmall(<32)={small_boxes} ({small_boxes/n_box*100:.2f}%) images_with_small={img_with_small} ({img_with_small/n_img*100:.2f}%)")
print(f"after resize to 1024 long edge, short<5px: {under5_after_1024} ({under5_after_1024/n_box*100:.2f}%)")
print(f"uav total={uav_total}, uav small={uav_small}; person small={person_small}")
print("\n-- class x bucket --")
print("class".ljust(12), *[b[0].rjust(7) for b in buckets], "  total")
for c in range(12):
    row = cls_bucket[c]
    print(CLASSES[c].ljust(12), *[str(row[b[0]]).rjust(7) for b in buckets], "  ", cls_total[c])
