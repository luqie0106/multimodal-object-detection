from math import ceil

def positions(L, t, ov):
    step = t*(1-ov)
    if L <= t:
        return [0]
    n = ceil((L-t)/step) + 1
    raw = [round(i*step) for i in range(n)]
    raw[-1] = L - t
    return raw

for t in (640,768,1024):
    for ov in (0.15,0.20,0.25):
        px = positions(1920,t,ov)
        py = positions(1080,t,ov)
        n = len(px)*len(py)
        print(f"tile={t} ov={ov:.0%}: nx={len(px)} ny={len(py)} tiles/image={n}  x={px} y={py}")
    print()

print("fixed-grid forward counts: 2x2 =", 4, " 3x3 =", 9, " (hard gate: <=6)")
