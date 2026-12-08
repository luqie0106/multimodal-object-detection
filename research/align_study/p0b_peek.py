"""P0-B exploration: IR channel structure / black border stats + a side-by-side peek sheet. Run on tx."""
import json, random, sys
import numpy as np, cv2
from pathlib import Path
DS = Path.home() / "projects/mmd/datasets/Train2000"
inv = json.load(open("/tmp/align_p0b/inventory.json"))["items"]
rng = random.Random(1)
pick = rng.sample(inv, 12) + [x for x in inv if x["stem"] == "00000376"]
tiles = []
for x in pick:
    v = cv2.imread(str(DS / "visible" / x["vis"]), cv2.IMREAD_COLOR)
    r = cv2.imread(str(DS / "infrared" / x["ir"]), cv2.IMREAD_COLOR)
    b, g, rr = [r[..., i].astype(int) for i in range(3)]
    chdiff = float(np.abs(b - g).mean() + np.abs(g - rr).mean()) / 2
    m = r.mean(2) > 8
    ys, xs = np.where(m)
    bbox = (xs.min(), ys.min(), xs.max(), ys.max()) if len(xs) else None
    print(x["stem"], x["vis_size"], "irchdiff %.2f" % chdiff, "frac>8 %.3f" % m.mean(), "bbox", bbox, "ir mean %.1f" % r.mean(), flush=True)
    s = 320 / v.shape[1]
    vv = cv2.resize(v, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    rr_ = cv2.resize(r, (vv.shape[1], vv.shape[0]), interpolation=cv2.INTER_AREA)
    tiles.append(np.concatenate([vv, rr_], 1)[:180])
rows = [np.concatenate(tiles[i:i + 2], 1) for i in range(0, 12, 2)]
cv2.imwrite("/tmp/align_p0b/peek.jpg", np.concatenate(rows, 0), [cv2.IMWRITE_JPEG_QUALITY, 85])
