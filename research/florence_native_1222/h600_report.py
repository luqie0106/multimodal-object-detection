"""Formatting only; scores and certificate are from the TX formal independent reader."""
from pathlib import Path
import sys,json,hashlib
D=Path(sys.argv[1]);r=json.loads((D/'result.json').read_bytes());v=json.loads((D/'verified.json').read_bytes());n=json.loads((D/'h600-complete.json').read_bytes()); assert v['result_sha256']==hashlib.sha256((D/'result.json').read_bytes()).hexdigest() and v['CPU_receipt_sha256']==hashlib.sha256((D/'h600-complete.json').read_bytes()).hexdigest()
p=r['results'];ti=r['iou'];assert len(ti)==10 and r['ground_truth']==4028 and r['new_scenes']==145
print('# Florence-2-base｜正式 H600，零训练、单次 CPU 原生盲导出\n')
print('固定原生 T 与同次输出中心水平镜像 S 独立 ×2 追加，两臂类别、分数、容量相同。A 和真实空槽使用原冻结回执。空槽与 A 是不同参照，不能当固定常数从所有结果扣除。\n')
print('|读出|12 类单模 mAP %|P2E2 mAP %（对 A，pp）|P13E2 mAP %（对 A，pp）|145 新场景对 A，P2 / P13 pp|\n|---|---:|---:|---:|---:|')
for k in 'TS':
 a,b=(p[z][k+'-A'] for z in ('P2E2','P13E2'));print('|%s|%.5f|%.5f（%+.5f）|%.5f（%+.5f）|%+.5f / %+.5f|'%(k,p['single']['mAP_pct'][k],p['P2E2']['mAP_pct'][k],a['delta_pp'],p['P13E2']['mAP_pct'][k],b['delta_pp'],a['delta_novel_pp'],b['delta_novel_pp']))
print('\n|比较|P2E2 / P13E2 Δ mAP pp|145 新场景 Δ pp|\n|---|---:|---:|')
for tj in ('T-S','T-null','S-null'):
 a,b=(p[z][tj] for z in ('P2E2','P13E2'));print('|%s|%+.5f / %+.5f|%+.5f / %+.5f|'%(tj,a['delta_pp'],b['delta_pp'],a['delta_novel_pp'],b['delta_novel_pp']))
print('\n|IoU|T 对 A，P2 新增/损失 TP|P13 新增/损失 TP|T 对两池同时新增的同一目标|原生同类新几何 P2/P13|既有新几何、又获最终新增 TP 的目标 P2/P13|\n|---|---:|---:|---:|---:|---:|')
for i,t in enumerate(ti):
 a,b=[p[z]['T-A'] for z in ('P2E2','P13E2')];g=lambda d,k:d[k][i]['gt']
 print('|%.2f|%d/%d|%d/%d|%d|%d/%d|%d/%d|'%(t,g(a,'tp_gain'),g(a,'tp_loss'),g(b,'tp_gain'),g(b,'tp_loss'),r['same_gt_new_both_pools']['T-A'][i]['gt'],g(a,'raw_exclusive_any'),g(b,'raw_exclusive_any'),g(a,'exclusive_also_realized'),g(b,'exclusive_also_realized')))
print('\n同一目标可出现在多个 IoU 档，不得加总。原生几何与实际最终新增的交集不能单独证明最终框源；融合后信用/容量与坐标也会改变。\n')
print('|类别|T−A P2E2 AP pp|T−A P13E2 AP pp|T−S P2/P13 pp|\n|---|---:|---:|---:|')
for i,c in enumerate(r['classes']):
 print('|%s|%+.5f|%+.5f|%+.5f / %+.5f|'%(c,*[p[z]['T-A']['class_delta'][i] for z in ('P2E2','P13E2')],*[p[z]['T-S']['class_delta'][i] for z in ('P2E2','P13E2')]))
print('\nCPU 原生 %d 图、%d 个合法框，前向 %.2f 核心绑定墙钟分钟，峰值 RSS %.2f GiB；回放评分 %.2f 核分钟、%.2f GiB。无 GPU，无生产。'%(n['images'],n['mapped_rows_each'],n['native_forward_wall_s']/60,n['rss_KiB']/2**20,r['cpu_cost']['cpu']/60,r['cpu_cost']['rss_KiB']/2**20));print('\n[完整聚合](h600-evidence/result.json) · [独立验读](h600-evidence/verified.json)')
