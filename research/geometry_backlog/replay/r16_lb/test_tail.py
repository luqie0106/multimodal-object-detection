"""Lightweight synthetic contract only, no H600/Test files or labels."""
from collections import Counter
import math
from fusion import tail,Box,submit

def box(c,x,score,w=.04):
    return Box(c,(x,.35,w,.08),score)

# Duplicate against an unchanged seat; same geometry different class is a
# distinct candidate. No cross-source duplicate pruning and equal scores stable.
anchor=[box(0,.3,.80),box(0,.67,.015)]
r=box(0,.3,1)
d=box(1,.3,.5)
f=box(1,.3,.5)
weak=box(2,.75,.02)
counts=Counter()
out,ids=tail(anchor,{12:[r,weak],13:[d],14:[f]},counts)
assert ids==[(0,0),(0,1),(13,0),(14,0)],ids
assert counts['slot12_rejected_duplicate_against_original']==1
assert counts['slot12_above_output_cutoff']==0
assert out[:2]==anchor and out[2]==out[3] and math.isclose(out[2].confidence,.015)
# Exact native .70 matched behavior is assumed only from stock function; here
# the identical weaker in-slot row must be removed once.
top=[box(0,.1,.9) for _ in range(99)]+[box(0,.1,.01)]
donor=[box(2,.45,.9),box(2,.45,.7)]
C=Counter()
z,ids=tail(top,{12:donor,13:[],14:[]},C)
assert len(z)==100 and ids[-1]==(12,0) and C['slot12_native_nms70']==1
assert C['total_accepted_new']==1 and C['displaced_original']==1
assert all(x is y for x,y in zip(z[:99],top[:99]))
# In an inapplicable frame preserve every original row including tie ordering.
out,ids=tail(anchor,{12:[],13:[],14:[]},Counter())
assert out==anchor and ids==[(0,0),(0,1)] and submit(anchor,0)==anchor
print('PASS synthetic original-seat ties, class-gated duplicates, true native ordinal, one NMS70, strict tail cutoff and fixed Top100')
