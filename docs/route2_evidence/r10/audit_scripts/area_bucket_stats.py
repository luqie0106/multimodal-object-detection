from pathlib import Path
from PIL import Image

ROOT = Path(r"D:\mmd-data")
VIS = ROOT / "visible"
LAB = ROOT / "labels"

area_small = area_med = area_large = 0
uav_small_area = 0
person_small_area = 0
total = 0
for img_path in sorted(VIS.glob("*")):
    if img_path.suffix.lower() not in (".jpg",".png"):
        continue
    lab_path = LAB / (img_path.stem + ".txt")
    with Image.open(img_path) as im:
        W,H = im.size
    for line in lab_path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip(): continue
        c,x,y,w,h = line.split()
        c = int(c)
        area = float(w)*W * float(h)*H
        total += 1
        if area < 32**2:
            area_small += 1
            if c == 10: uav_small_area += 1
            if c == 0: person_small_area += 1
        elif area < 96**2:
            area_med += 1
        else:
            area_large += 1

print(f"total={total}")
print(f"COCO area<1024 (small): {area_small} ({area_small/total*100:.2f}%)")
print(f"area 1024-9216 (medium): {area_med} ({area_med/total*100:.2f}%)")
print(f"area>9216 (large): {area_large} ({area_large/total*100:.2f}%)")
print(f"uav small by area={uav_small_area}; person small by area={person_small_area}")
