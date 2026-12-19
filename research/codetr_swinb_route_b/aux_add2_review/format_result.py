"""Format compact signed metrics only; does not load candidates or score."""
import json,sys
x=json.load(open(sys.argv[1]))
if x['outcome']!='B_SEALED_HEADS_FIXED_INDEPENDENT_ADD2_COMPLETE':raise ValueError('no formal complete result')
a=x['report']
h=json.load(open(sys.argv[2]))['baseline']
pool=('P2E2','P13E2')
arm=('ATSS_add2','ROI_add2','ATSS_ROI_add2_each')
metric=((0,'mAP'),(1,'AP50'),(6,'AP75'),(9,'AP90'),(10,'AP95'))
print('| Pool / recipe | mAP50–95 | Δ pp (95%) | AP50 | AP75 | AP90 | AP95 | ΔAP90 / ΔAP95 | Positive folds |')
print('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
for p in pool:
    v=h[p]['base']
    print(f"| {p} / Q32 REF | {v[0]:.5f} | — | "+' | '.join(f'{v[i]:.4f}' for i in (1,6,9,10))+" | — | — |")
    for q in arm:
        z=a[p+'-'+q];d=z['vs_Q32'];ci=d['ci95'];m=z['ap']
        print(f"| {p} / {q} | {m[0]:.5f} | {d['delta'][0]:+.5f} [{ci[0][0]:+.5f}, {ci[1][0]:+.5f}] | "+
             ' | '.join(f'{m[i]:.4f}' for i in (1,6,9,10))+
             f" | {d['delta'][9]:+.4f} / {d['delta'][10]:+.4f} | {sum(i>0 for i in d['fold'])}/5 |")
print('\n| Pool / recipe | + / − matched at .50 | .75 | .90 | .95 |')
print('|---|---:|---:|---:|---:|')
for p in pool:
    for q in arm:
        d=a[p+'-'+q]['vs_Q32'];n,l=d['new'],d['loss']
        print(f"| {p} / {q} | "+' | '.join(f'{n[i]} / {l[i]}' for i in (0,5,8,9))+" |")
