"""Synthetic arithmetic pressure only; no dataset, scorer, NumPy or GPU."""
from dual_witness import release, Carrier, Raw, same_ticket_control
from random import Random
from collections import Counter
import time,json
rg=Random(9462)
def row():
    return (.25+.5*rg.random(),.25+.5*rg.random(),.03+.35*rg.random(),.03+.35*rg.random())
t=time.process_time();w=time.perf_counter()
n=32
stats=Counter()
for j in range(n):
    base=[Carrier(str(k),k%12,row(),.05+.70*rg.random()) for k in range(480)]
    clone=[]
    for k,x in enumerate(sorted(base,key=lambda x:-x.score)[:24]):
        a,b,p,q=x.xywh
        clone.append(Carrier("q"+str(k),x.category,(a+.015*p,b,p,q),x.score-.0004))
    rows=(*base,*clone)
    raw=[Raw(f,f,k,k%12,row(),.60,k) for f in ("D","R","E") for k in range(300)]
    active,log=release(rows,raw,.90)
    same_ticket_control(rows,raw,.9,active,log)
    stats["checked"]+=log["checked"]
    stats["action"]+=log["action"]!="identity"
print(json.dumps(dict(synthetic_images=n,carriers_per_image=len(rows),raw_per_image=len(raw),
    stats=stats,cpu_s=time.process_time()-t,wall_s=time.perf_counter()-w,
    excludes_actual_fusion_loading_and_E05=True,no_actual_predictions_read=True),indent=2))
