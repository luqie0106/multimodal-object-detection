"""Summarise only sealed B-side evidence. Not a production or H600 estimate."""
import json,sys
from pathlib import Path
d=Path(sys.argv[1]);n=int(sys.argv[2]);x=json.loads((d/f'audit-{n}.json').read_bytes());r=json.loads((d/f'readback-{n}.json').read_bytes());v=x['cohorts']
out=[f"# Florence-2-base official native OD · B{n}",f"Detic同名单 {n} 图／{x['scenes']} 场景，{x['GT']} GT。原始 {r['totals']['native']} 个解码框，{r['totals']['mapped']} 个映射至冻结词表，{r['totals']['unknown']} 未映射，{r['totals']['degenerate']} 退化；逐框匹配官方解码和位置词置信，镜像毁损对照保留容量。",f"12 类原生 mAP50–95：T {x['map']['T']['mAP']:.5f}%；S {x['map']['S']['mAP']:.5f}%。不是成熟池得分，不代表净新增 TP。","", "|IoU|三旧流缺几何 GT|T 独占 / S 独占 / 两臂均中|缺几何 T 独占所涉场景|全部 T / S 原生 TP|","|---|---:|---:|---:|---:|"]
for j,(t,y) in enumerate(v.items()):
 z=y['strict_old_geometry_missing'];g,s,b=z['T_only'],z['S_only'],z['both'];out.append(f"|{t}|{z['eligible']['GT']}|{g['GT']} / {s['GT']} / {b['GT']}|{g['scenes']}|{x['counts']['T']['native_TP_at_t'][j]} / {x['counts']['S']['native_TP_at_t'][j]}|")
out+=['',f"audit-{n}.json 含逐类、逐阈值、原池同类误分与已有几何分层；readback-{n}.json 对照聚合和天选私有分片，未上传图像、文本序列或逐图候选。"]
print('\n'.join(out))
