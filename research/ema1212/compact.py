"""Summarize small TX receipts only, including scene-paired arm contrasts."""
from pathlib import Path
import json,numpy as np
run=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
results={};exports={};times={};pairs={}
for f in sorted(run.glob('*/*.result.json')):
    q=read(f);times[q['stage']]=[q['exit_code'],round(q['finished']-q['started'],2)]
for f in sorted(run.glob('*/export.json')):
    exports[f.parent.name]=read(f)
for kind in ('diagnostic','result'):
    for f in sorted(run.glob('*/'+kind+'.json')):
        results[f.parent.name]=read(f)
for a,b in [('raw100','E100'),('raw120','E120'),('raw120','raw100'),('aligned','E120'),('aligned','E100'),
            ('segment','E120'),('E120BN','E120'),('raw120BN','raw120'),('raw120BN','E120BN'),
            ('raw100BN','raw100'),('E100BN','E100'),('raw120BN','raw100BN'),('E120BN','E100BN'),('raw100BN','E100BN')]:
    if a not in results or (b!='E100' and b not in results):continue
    def bs(t):return np.load(run/(('E100' if t=='E100' else t+'-E100')+'-nms70.npy'))
    y=results['E120']['nms70']['base'] if b=='E100' else results[b]['nms70']['ap']
    pairs[a+'-'+b]=[results[a]['nms70']['ap']['mAP50-95']-y['mAP50-95'],*np.percentile(bs(a)-bs(b),[2.5,97.5]).tolist()]
for a in ('aligned','segment','E120BN','raw120BN'):
    for key in ('P2','P13'):
        if key not in results.get(a,{}):continue
        diff=np.load(run/(a+'-'+key+'.npy'))-np.load(run/('E120-'+key+'.npy'))
        pairs[a+'-E120-'+key]=[results[a][key]['ap']['mAP50-95']-results['E120'][key]['ap']['mAP50-95'],*np.percentile(diff,[2.5,97.5]).tolist()]
attempts=[]
for f in sorted(run.glob('*/*.attempt-*.json')):
    q=read(f)
    if q['exit_code']:attempts.append(dict(stage=q['stage'],file=str(f.relative_to(run)),exit=q['exit_code'],seconds=q['finished']-q['started']))
prod={f.parent.name:read(f) for f in run.glob('delivery/*/manifest.json')}
print(json.dumps(dict(failed_attempts=attempts,results=results,exports=exports,queue_exit_seconds=times,paired_delta_low_high_pp=pairs,production=prod),indent=1))
