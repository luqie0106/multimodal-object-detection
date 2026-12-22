"""Create concise Chinese report from acquired aggregate, compare prior 42 frozen endpoints.
Python standard library only; includes no model or production code."""
import csv,json,statistics as st,math
from pathlib import Path
D=Path(__file__).resolve().parent
q=json.loads((D/'result.json').read_text());proof=json.loads((D/'before-labels.json').read_text())
panel=list(csv.DictReader((D/'../independent_detection_audit_20261222/effects.csv').open()))
def corr(a,b):
 aa=[x-st.mean(a) for x in a];bb=[y-st.mean(b) for y in b];dd=math.sqrt(sum(x*x for x in aa)*sum(y*y for y in bb))
 return None if not dd else sum(x*y for x,y in zip(aa,bb))/dd
def fmt(x,n=5):return f'{x:+.{n}f}' if x is not None else '不可定义'
def line(*x):out.append(' '.join(map(str,x)))
out=[]
line('# 成熟研究双池的真正空追加槽：冻结 CPU 回放')
line('');line('对照合同：审计 [c3282ce8 §2.1](../independent_detection_audit_20261222/README.md)。普通 A（保留 Swin-L/B，H2-E10 替 C3）与完全无候选的权重为 2 的注册槽对比；唯一变量是多一个合法零行输入和与其对应的元数据。普通 A 不等于线上 #250。未训练、未推理、未读取 Test1000、未调参，未改生产。')
line('');line('|池|A → 空槽权重总和|基线真实 mAP%|空槽真实 mAP%|Δ pp|145 图 Δ pp|复现 600 图最大绝对行误差|')
line('|---|---|---:|---:|---:|---:|---:|')
for p in ('P2E2','P13E2'):
 v=q['pools'][p];w=proof['predictions'][p];line(f"|{p}|{sum(w['slot_weights']['A'])}→{sum(w['slot_weights']['null'])}|{v['baseline_mAP_pct']:.5f}|{v['null_mAP_pct']:.5f}|{fmt(v['delta_pp'])}|{fmt(v['novel145_delta_pp'])}|{w['max_A_row_error']:.3g}|")
line('');line('官方 E05 全 12 类、4028 GT、十档阈值。实际空槽仅注册：600/600 图均零原生行，权重被真实 WBF 使用；不是跳过追加，也不是用低分伪框。封存输出后才执行计分，A 与已归档 27 路逐图比较；空槽 AP 经独立 E05 比对，赢家按相同 GT 顺序核对。')
line('');line('## 哪些类发生了共同变化？')
line('|类|空槽 Δ P2 / P13 (pp)|历史 42 项 Δ 中位 P2 / P13|');line('|---|---:|---:|')
vec={}
for p in ('P2E2','P13E2'):
 panelp=[r for r in panel if r['comparison']=='append' and r['pool']==p];assert len(panelp)==42
 v=q['pools'][p];dd=v['per_class_delta_pp'];vec[p]=([dd[c] for c in q['classes']],[st.median(float(r[c]) for r in panelp) for c in q['classes']])
for j,c in enumerate(q['classes']):
 line('|'+c+'|'+ ' / '.join(fmt(vec[p][0][j]) for p in vec)+'|'+' / '.join(fmt(vec[p][1][j]) for p in vec)+'|')
for p,(x,y) in vec.items():
 mask=[j for j,c in enumerate(q['classes']) if c not in ('light','tricycle')]
 line('');line(f"{p}：空槽向量 vs. 历史 42 端点逐类中位的描述性 Pearson r = {fmt(corr(x,y),3)}；去掉 light、tricycle 后 {fmt(corr([x[j] for j in mask],[y[j] for j in mask]),3)}。共享基准及样本，不能作独立显著性或各真实机制因果份额的估计。")
line('');line('## 观察到的实际变化')
line('|池 / 阶段|新增 / 丢失几何身份|分数变化的共同框|改变同类内共同框排序的图×类数|')
line('|---|---:|---:|---:|')
for p,ss in q['stages'].items():
 for k,v in ss.items():line(f"|{p} · {k}|{v['geometry_added']} / {v['geometry_lost']}|{v['confidence_changed']}|{v['within_image_class_rank_changes']}|")
line('');line('精确身份键为 (类别, cx, cy, w, h)，每张图单独比较。相同键去重后比较同类别内共同框按得分的顺序；不把行号变化误算为新几何。Pre200 行包括 C4/Best 旁路。图内排序、跨图 AP 排序、TP 总数是不同量。两条对照路径为同一个正式 compose 的同一 “REF” 模式，探针调用原函数并原样返回，只观测五个中间输出。')
for p,v in q['pools'].items():
 line('');line(f"**{p}**（.50 到 .95）：新增 TP {v['TP_gain']}；丢失 TP {v['TP_loss']}；同 GT 仍为 TP 但获胜几何有变：{v['different_winner_geometry_when_both_TP']}。")
line('');line('## 已有真实追加臂中，没有该类原生行的图')
line('以历史 OmDet ×2 为既有真实臂，固定 score/candidates 原始 SHA，只做条件读数，不重合成该臂。对每类分别取该类 **OmDet 原生行数为 0** 的图，在同一批图上按官方 E05 计算该类 AP；其他类可以有 OmDet 框。集合不同，不能将本表逐类数值平均当作全库总体 AP。')
line('|类|图 / GT|P2 空槽−A / 真实−A|P13 空槽−A / 真实−A|');line('|---|---:|---:|---:|')
for c in q['classes']:
 c2=q['pools']['P2E2']['zero_OmDet_class_image_subset'][c]
 cells=[]
 for p in ('P2E2','P13E2'):
  ap=q['pools'][p]['zero_OmDet_class_image_subset'][c]['ap_pct'];cells+=[' / '.join(fmt(ap[k]-ap['A']) for k in ('null','OmDet'))]
 line(f"|{c}|{c2['images']} / {c2['gt']}|{cells[0]}|{cells[1]}|")
line('');line('## 裁决')
line('**空追加槽本身足以制造双池总体微正和多项共同类别变化**，不包含一个新框：灯具类 +0.32778 / +0.49033，P2 三轮车 +0.53558。对 OmDet 不产生一行灯具候选的那 596 图（406 个灯具 GT），真实 OmDet 相对 A 的灯具 AP 仍涨 +0.33315 / +0.47217，而空槽为 +0.32219 / +0.45939。不能把这样的类 AP 增量直接归因于新检测器对该类的视觉识别。')
line('两池 WBF 均是 0 新几何 / 0 丢失几何；参与 WBF 置信归一的源数和权重总和发生变化，之后旁路资格、信用重排和最终入选集合实测随之改变。最终新增几何身份 225 / 195，均不是空槽生成的新框，只是既有框在输出中的去留。双池都有部分目标实际得、失 TP；在共同 145 图总体反而下降。仅这些阶段读数不能分开各后处理步骤的独立因果份额。')
line('**如何用于后续审查：** 保留这份对照作为研究池追加的负对照，不修改算法、不推荐把空槽投入生产，也不从每个真实结果统一扣除 0.02852 / 0.01897 pp。机制性结论仍以同容量破坏对照与相关目标的原生证据及最终 TP 区分。')
line('');line('## 复验与保留')
line('真实运行入口 [RUN.sh](RUN.sh)、[replay.py](replay.py)，[CPU 回执 / 正式分数](result.json) 和 [两池 60 个断点及基线校验](before-labels.json)。原始逐图无标签输出、每 20 图可独立验读的断点和两池时戳日志仅在研究盘持久保存。首个 attempt 因 NumPy 标量不能直接写入 JSON 而终止，当时没有批次发布；保存原日志和脚本散列，第二次仅修正标量序列化后完成。另一个 CPU 进程冷读 60 个批次及独立评分文件，[逐类 TP 与验读](receipts/independent-readback.json) 可复查。')
line('');line('计算资源（天选，Fusion、nice 19、CPU 6、单线程、无 GPU）：'+str(q['compute'])+'。')
(D/'README.md').write_text('\n'.join(out)+'\n')
