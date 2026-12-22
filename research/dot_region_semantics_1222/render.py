"""Generate compact result tables from sealed aggregates (repository omits target-level tensors)."""
import json,sys
from pathlib import Path
root=Path(__file__).resolve().parent
A=json.loads((root/'aggregate-96.json').read_text())
P=json.loads((root/'aggregate-48.json').read_text())
classes=('person','boat','animal','seat','sign','bicycle','car','ball','light','garbage can','uav','tricycle')
r=[]
def w(x=''):r.append(x)
w('# OWLv2 区域语义对 ECDet-X 分类的条件增量：冻结训练域读出')
w()
w('本表比较给定同一学生特征后，**保留教师实例身份**是否优于同类异景错配。真实/错配拟合的样本、容量和优化完全相同，所有留出对象均使用真实教师。正的 S−T（NLL）才意味着教师的实例对应有用；负的 Student−T 意味着额外教师读出还不如学生基线。都是训练侧对象诊断，不是 AP。')
w()
w(f"固定 96 景、每景一张，{A['gt_total']} 个合法 GT，{A['disjoint_usable']} 个同时满足不重叠前景、有效近邻背景和同面积无标注重叠窗口。排除原因可重叠：与其他已标 GT 框交叠 {A['gt_box_overlaps_other_annotation']}、缺前/背景 token {A['no_ring_support']}、无安全平移区域 {A['no_clean_shift']}。同一张图的邻居和所有重复实例不跨留出折。")
w()
w('|对象|GT / 场景|学生 NLL|加真教师 NLL|加错配教师 NLL|S−T|学生−T|T 对学生纠正/损坏|T 对 S 纠正/损坏|')
w('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
def row(l,a):
 if not a['gt']:return w(f'|{l}|0|—|—|—|—|—|—|—|')
 k=a['nll'];w(f"|{l}|{a['gt']} / {a['scenes']}|{k['student']:.4f}|{k['ST']:.4f}|{k['SS']:.4f}|{a['S_minus_T_NLL']:+.4f}|{a['student_minus_T_NLL']:+.4f}|{a['corrected_vs_student']}/{a['damaged_vs_student']}|{a['corrected_vs_perm']}/{a['damaged_vs_perm']}|")
for l,k in [('全部','all'),('训练折有类别支持','supported'),('教师同类定位不优于学生','teacher_not_better'),('旧 +.02 几何门外代理','old_geometry_gate_closed'),('教师无同类 .50 匹配','teacher_no_match50'),('任意类教师定位不优','any_class_teacher_not_better'),('小于一个 OWL token','subtoken'),('至少一个 OWL token','nonsubtoken')]:row(l,A['conditions'][k])
row('预定前 48 景',P['conditions']['all'])
row('前 48 景：教师定位不优',P['conditions']['teacher_not_better'])
w()
for title,z in [('全体',A['conditions']['all']),('教师同类定位不优于学生',A['conditions']['teacher_not_better'])]:
 k=z['nll'];acc=z['accuracy']
 w(f"**{title}。** 教师前景 / 近邻背景 / 同面积错位区域 NLL：{k['foreground']:.4f} / {k['background']:.4f} / {k['misplaced']:.4f}；同三项正确率 {100*acc['foreground']:.1f}% / {100*acc['background']:.1f}% / {100*acc['misplaced']:.1f}%。学生、T、S 正确率 {100*acc['student']:.1f}% / {100*acc['ST']:.1f}% / {100*acc['SS']:.1f}%。同景归并的 T 胜/平/负 {z['scene_win_tie_loss']}；等景 S−T {z['scene_equal_S_minus_T']:+.4f}，按场景整组抽样的对象加权区间 {z['paired_scene_resampling_95'][0]:+.4f} 至 {z['paired_scene_resampling_95'][1]:+.4f}（描述性，不是准入门槛）。")
 w()
w('### 教师定位不优，不同类别的增量')
w('|类别|GT|场景|S−T NLL|学生−T NLL|T 对学生纠正/损坏|')
w('|---|---:|---:|---:|---:|---:|')
for i,c in enumerate(classes):
 d=A['class_notbetter'][str(i)]
 w(f"|{c}|{d['gt']}|{d['scenes']}|{d['S_minus_T_NLL']:+.4f}|{d['student_minus_T_NLL']:+.4f}|{d['corrected_vs_student']}/{d['damaged_vs_student']}|" if d['gt'] else f"|{c}|0|0|—|—|—|")
w()
w('### 等尺度空教师与最终决定')
w('为了区分添加新信息与组合特征归一化的影响，前 48 景读出后、96 景结束前增加等尺度空教师检查。把同一组合中的教师块精确置零，保留学生块的尺度和正则。96 景上，真教师优于空块（全体 NLL 降低 0.02985、定位不优组降低 0.03582），但不优于等容量的同类异景教师。不能把相对未缩放学生的下降都归咎于教师信息。')
w()
w('**结论：封存本版，不申请原估 60–100 分钟的三臂 GPU。** 固定 48 景子集的弱正结果在 96 景主分析中翻转。主分析 T/S 谁判对谁判错没有发生一次翻转；两者对两个目标的预测类别不同，但都错。教师前景含类别信息，却未表现出可交给强学生的额外实例信息。这不是对其他蒸馏路线或线上表现的否定。')
w()
w('### 审计与耗时')
w('天选 fusion 实际 CPU 提取循环为 19 分 47 秒（不含启动和权重核验），提取进程峰值 2,999 MiB。96 份特征分片全部独立重算 SHA，与各自封存值一致。初次接续器因 fusion 的 Python 未暴露 os.pidfd_open 退出，保留原异常日志；改为 libc 的同一系统调用后完成读出，不重复提取。见 [运行回执](cpu-receipt.json)、[主要聚合](aggregate-96.json)、[等尺度对照](equal-scale-null-96.json)。')
w()
w('### 限制')
w('教师/学生可见目标与遮挡程度不同，足够干净的双背景对照会偏向孤立物体。冻结主干早已见过训练图，只有读出参数按场景隔离。教师前景读出强不代表可部署分类器提升，教师的几何劣势是已保留框的比较，不是整个 KD 链逐查询复现；不能从本表推断总体 mAP、最终新增 TP 或线上变化。')
w()
w('样本、目标、预测与恢复状态仅在天选研究盘；仓库只存代码和聚合。')
(root/'RESULT.md').write_text('\n'.join(r)+'\n')
