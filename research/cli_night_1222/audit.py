"""Read existing TX training records. No model execution, rescoring or data export."""
from pathlib import Path
import json, statistics as st
R=Path.home()/'projects/mmd/runs/research'
D=Path.home()/'.local/share/mmd-q-ssd-20261221'
tasks=[None]+json.loads((R.parent/'ops/training-queue/state.json').read_bytes())['tasks']
def root(i):return Path(tasks[i]['spec']['directory'])
def lines(p):return [json.loads(x) for x in p.read_text().splitlines() if x.startswith('{')]
def means(xs,n):
    return [round(st.mean(xs[i:i+n]),6) for i in range(0,len(xs),n)]
out={}
for i in (346,350,351):
    p=next((root(i).parent/'train').glob('train-*.jsonl'))
    a=lines(p)
    assert [x['step'] for x in a]==list(range(1,len(a)+1))
    item=dict(updates=len(a),median_s=st.median(x['seconds'] for x in a),
              reserved_B=max(x['reserved'] for x in a),window=175 if i==346 else 700)
    for k in a[-1]['arms']:
        b=[x['arms'][k] for x in a]
        loss=[x['loss'] for x in b]
        if i==346:
            item[k+'_components']=[means(list(col),175) for col in zip(*loss)]
            loss=[c+3*p+.25*f for c,p,f in loss]
        item[k]=dict(mean_loss=means(loss,item['window']),last_lr=b[-1]['lr'])
    out[i]=item
for i in (297,299,303,305,307,309,301,302):
    a=sorted((x for p in root(i).glob('*.stdout.log') for x in lines(p) if 'loss' in x and 'step' in x),key=lambda x:x['step'])
    if a:
        out[i]={e:dict(logged=len(z),mean_logged_loss=st.mean(x['loss'] for x in z),last_step=z[-1]['step'],lr=z[-1].get('lr')) for e in sorted({(x['step']+699)//700 for x in a}) if (z:=[x for x in a if (x['step']+699)//700==e])}
for i,paths in [(219,sorted(root(219).parent.glob('e*/fit/progress.jsonl'))),(218,[root(218).parent/'updates.jsonl'])]:
    out[i]={}
    for p in paths:
        a=lines(p)
        for e in sorted(set((x.get('update',x.get('step'))+699)//700 for x in a)):
            z=[x for x in a if (x.get('update',x.get('step'))+699)//700==e]
            out[i][e]=dict(logged=len(z),mean_loss=st.mean(x['loss'] for x in z),last_lr=z[-1].get('lrs',z[-1].get('group_lr')),peak_logged_B=max((x['reserved'] for x in z if 'reserved' in x),default=None))
out[241]={}
for k in ('real','lowpass'):
    a=json.loads((root(241).parent/(k+'-smoke.json')).read_bytes())['all_steps']
    out[241][k]=dict(steps=len(a),mean_loss8=means([x['loss'] for x in a],8),lr_factor=a[-1]['lr_factor'])
rp=[float(x.split()[3]) for x in (R/'rp9-b700-20261217a-recovery/train-export.log').read_text().splitlines() if x.startswith('step ')]
out['rp9']=dict(logged=len(rp),mean_logged_loss_per_700=means(rp,7))
for k,v in json.loads((D/'dot-rp9-lineage-1222/score/result.json').read_bytes())['results'].items():
    out['rp9'][k]={s:t for s,t in v.items() if s=='mAP_pct'}
    for s,t in v.items():
        if 'null' in s:out['rp9'][k][s]={u:t[u] for u in ('delta_pp','delta_novel_pp')}
for i in list(out):
    if type(i)==int: out[i]['queue_id']=tasks[i]['spec']['id']
print(json.dumps(out,indent=2,allow_nan=False))
