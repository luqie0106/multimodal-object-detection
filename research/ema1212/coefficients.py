"""Kiro b9f6e61 solve_beta, using actual C4 update counters, not rounded report labels."""
import math,json
from pathlib import Path

def beta(early,late,ages,target,hi):
    def weights(n):
        a=[0.] * len(ages)
        prod=1.
        for s in range(n,0,-1):
            d=.9999*(1-math.exp(-s/1000))
            a[s]=(1-d)*prod
            prod*=d
        a[0]=prod
        return a
    a,b=weights(early),weights(late)
    lo=0.
    for _ in range(60):
        mid=(lo+hi)/2
        w=[(1+mid)*y-mid*x for x,y in zip(a,b)]
        mean=sum(v*t for v,t in zip(w,ages))
        if late==35000:mean/=700
        if mean>target:lo=mid
        else:hi=mid
    return (lo+hi)/2

def get(arm):
    if arm=='ecK2':c=.49656792210834083;return c/(1-c)
    if arm=='segment':c=.7389604268559415;return c/(1-c)
    if arm=='ecS1':return beta(28000,35000,range(35000,-1,-1),9.85537540240009,1.)
    if arm=='aligned':
        p=Path('runs/archive/autodl-teammate')
        u=[0]
        for f in ('r39-runs/c4-rgb1024','c4-final120-77f7fd4/train'):
            u.extend(int(json.loads(line)['ema_updates']) for line in (p/f/'epochs.jsonl').read_text().splitlines())
        assert u[100]==8786 and u[120]==10546
        ages=[120.]+[120-(e+(s-a)/(b-a)) for e,(a,b) in enumerate(zip(u,u[1:])) for s in range(a+1,b+1)]
        return beta(8786,10546,ages,17.32175015463953,4.)
