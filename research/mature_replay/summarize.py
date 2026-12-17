"""Summarize immutable comparator receipts; no candidate or label reads."""
from pathlib import Path
import json
def load(p):return json.loads(Path(p).read_text())
d=load('prior/reused.json')
p=d['historical']
lines=['# 成熟 IRX S0 逐项成绩','',
'比赛 mAP 为 12 类 50–95 十档宏平均，表中 mAP 为 %，差值和区间为 pp。95% 为 600 次配对场景重采样的百分位区间，不校正并行探索；同一批历史图像与标签，不是独立复现。折列仅统计逐折差值正数。严格定位列是该档新增/丢失的 GT 数，不代表召回总数变化。星号为引用，不重复核算。','']
for name in ('P13E2','P2E2'):
    arms={}
    if name=='P13E2':
        p13=p['FD05_admit']
        arms['REF*']=dict(ap=p13['REF'],delta=[0])
        arms['FD05*']=dict(ap=p13['FD05_admit'],**{k:p13[k] for k in ('new','loss','ci95','fold','delta')})
        old=p['IRX_K']
        k=old['comparison']
        arms['K*']=dict(ap=[old['metrics']['pool:K']['mAP50-95']*100],delta=k['point'],fold=k['folds'][0],ci95=list(zip(*k['ci95'])),new=[old['strict'][z]['gains'] for z in ('0.9','0.95')],loss=[old['strict'][z]['losses'] for z in ('0.9','0.95')])
    else:arms['REF']=load(name+'-REF.json')['arms']['REF']
    y=p['E1400'][name]['scores'];arms['E1400*']=dict(new=y['gained'],loss=y['lost'],**y)
    for prefix in ('', 'rank-hx/', 'joint/'):
        for path in sorted(Path(prefix or '.').glob(name+'-*.json')):
            if 'arms' in load(path):arms.update(load(path)['arms'])
    ref=next(iter(arms.values()))['ap'][0]
    lines+=['## '+name+'：原始 IRX S0 '+f'{ref:.6f}'+'%', '', '| 机制 | mAP | 对 REF | 95% | 正折 | AP90 新/失 | AP95 新/失 |','|---|---:|---:|---|---:|---:|---:|']
    for key,v in sorted(arms.items(),key=lambda x:-x[1]['ap'][0]):
        ap=v['ap'][0];delta=v['delta'][0];assert abs(ap-ref-delta)<1e-7,(key,ap,ref,delta)
        if key.startswith('REF'):
            lines.append(f'| {key} | {ap:.6f} | 0 | — | — | — | — |');continue
        ii=f"[{v['ci95'][0][0]:+.4f}, {v['ci95'][1][0]:+.4f}]"
        lines.append(f"| {key} | {ap:.6f} | {delta:+.6f} | {ii} | {sum(t>0 for t in v['fold'])}/5 | {v['new'][-2]}/{v['loss'][-2]} | {v['new'][-1]}/{v['loss'][-1]} |")
    path=Path('joint/'+name+'-effects.json')
    if path.exists():
        lines+=['','每个联合臂只用一个上游加 A-raw；差值按同一向量配对，I=联合−上游−A-raw+REF。','',
        '| 上游 | 联合−上游 | 联合−A-raw | 交互 I | I 的 95% |','|---|---:|---:|---:|---|']
        for tag,v in load(path).items():
            lines.append(f"| {tag} | {v['vs_upstream']['delta']:+.6f} | {v['vs_Araw']['delta']:+.6f} | {v['I']['delta']:+.6f} | [{v['I']['ci95'][0]:+.5f}, {v['I']['ci95'][1]:+.5f}] |")
    lines.append('')
lines.extend(['同目录同名单臂 JSON 为第一批来源与信用拆分；rank-hx/ 为排序和受限几何；joint/ 为实测联合与单项信用迁移；prior/reused.json 为旧证据摘要。具体置信门、支持与信用定义以各 PROTOCOL.md 为准。',''])
Path('SCORES.md').write_text('\n'.join(lines))
