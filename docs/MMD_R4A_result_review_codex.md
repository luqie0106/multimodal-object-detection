# MMD R4-A Fold0 独立结果审查

2026-11-24（JST） · Codex · E 集 81 张、61 个复核场景组 · AP 用百分数，差值用百分点（pp）

## 执行摘要

**B、C 均不晋级。将下一段 GPU 时间用于生成定位更准的新候选。** B 的 mAP50–95 为 **24.2956%（+0.0764 pp）**，成组区间跨 0，未达 +0.5 pp。C 为 **24.1292%（−0.0901 pp）**，AP75 **−0.4034 pp**，触发暂停线。C 在 .75 少匹配 8 个 GT，按十档质量标签有 44 个改框改善、59 个退化。两次折内训练与六路采集完整，清单内场景隔离成立。场景关系来自视觉复核与保守联组，置信范围受真实场景 ID 缺失制约。[正式评分与区间](../runs/val/mmd-r4a-fold0-screen/comparison.json) · [完整性审计](../runs/val/mmd-r4a-fold0-screen/integrity.json)

| E 上冻结方案 | mAP50–95 | Δ vs A | AP50 | AP75 | AP90 | AP95 |
|---|---:|---:|---:|---:|---:|---:|
| A · 六路原始 WBF | **24.2192** | 0 | 39.9208 | 25.8424 | 3.0501 | 0.5444 |
| B · 固定框、质量重排 | 24.2956 | +0.0764 | 39.9418 | 25.9739 | 3.0867 | 0.5356 |
| C · 固定排序、簇内选择 | 24.1292 | −0.0901 | 40.0467 | 25.4390 | 3.0252 | 0.5569 |

最后一次已验证的八路历史最高为 **48.5842%**，距 50% **1.4158 pp**。E 六路来自两个新训练权重和不同场景，正式表中的分数和变化只适用于该代理实验。历史最佳、权重和提交文件保持原样。正式 CPU 拟合仅执行一次，D 未执行。[正式评分 `cases.*.metrics`、`delta_pp`](../runs/val/mmd-r4a-fold0-screen/comparison.json) · [历史八路原件 `cases.replace_b2long_add_r0_r1`](../runs/val/mmd-r3-r0r1-b2long-150ep-score/comparison.json)

## 1. 训练、采集和数据隔离

| 角色 | 图数 | 组数 | 实际用途 |
|---|---:|---:|---|
| F | 334 | 225 | RGBDT 和 RGB 检测器训练 |
| S | 43 | 30 | 各自选 `best.pt` |
| Q | 81 | 60 | 两套模型都未用于训练或选模的提议；拟合岭回归 |
| E | 81 | 61 | 两套模型都未用于训练或选模的提议；预测冻结后评分 |

- **进程与文件。** 总任务、RGBDT、RGB、采集的独立 `exit_code.txt` 均为 0，后三阶段 stderr 均为空。总日志逐项记录 prepare、RGBDT、RGB、collect 四个阶段退出 0。UTC 05:39:35 到 06:31:34，约 52 分钟。两个 CSV 都有连续 1–60 轮且数值有限。两份 stdout 均记录完成 60 轮、导出 last/best 并重新验证 best，采集 stdout 顺序与六路协议一致。本地缺少独立 prepare 和成功 Preflight 的日志，prepare 有总日志及清单作交叉印证。启动器在 `Run` 中先执行 Preflight 成功才进入 prepare。无法从拉回材料逐项复核 Windows 当时的 Preflight 输出。[调度与总日志](../runs/val/mmd-r4a-fold0-job-logs/job.log) · [RGBDT 日志](../runs/rgbdt/mmd-r4a-fold0-rgbdt-logs/) · [RGB 日志](../runs/rgbdt/mmd-r4a-fold0-rgb-logs/) · [采集日志](../runs/val/mmd-r4a-fold0-collect-logs/) · [启动器与预检](../run_mmd_r4a_windows.ps1) · [Preflight 实现](../r4a_preflight.py)
- **清单实证。** 官方原 1400/600 的清单哈希由正式加载入口核验。导出的 `fit.txt`、`select.txt` 与两个训练目录 `data/{train,val}.txt` 按顺序逐行一致，文件名与 reviewed split 对应，实际 `args.yaml.data` → `data.yaml` → 清单链闭合。四角色共 539 个不同 stem，全部来自原训练侧，与旧 600 的 stem 和复核组均无交集，角色之间同样如此。原 1400 中排除与旧 600 连通的 861 张（原草案 252、新增 609）。Mac ZIP 的 539 条标注路径和对应三模态文件名都存在。E 最终组大小为 46×1、11×2、3×3、1×4，旧草案的 161 个代理组未参与统计。[正式分组 `scene_review` 和 `roles`](../runs/val/mmd-r4a-scene-reviewed.json) · [导出清单](../runs/val/mmd-r4a-fold0-manifests/) · [RGBDT 数据](../runs/rgbdt/mmd-r4a-fold0-rgbdt/data/) · [RGB 数据](../runs/rgbdt/mmd-r4a-fold0-rgb/data/) · [清单校验](../r4a_scene_split.py) · [训练数据入口](../train_bt.py)
- **场景结论的边界。** 最终复核以原始可见光图的内容近邻、ORB/RANSAC、前缀及联系表合组。保留的 376 组里有 269 个没有已验证场景 ID 的单图组、77 个存在未确认视觉联边但组内放在同角色的组、28 个没有独立 ID 的草案组和 2 个补拍别名组。连通约束有真实视觉证据，弱匹配可能过度并组，跨视角及外观变化也可能漏连。程序检查证明的是**基于这份组表**的隔离。候选在 Q/E 共同采集，但采集器只读图像。正式 screen 在 Q 拟合并为 E 固定三组输出后才读 E 标签，旧 600 标签没有进入拟合、参数选择或预测。[正式分组 `scene_review.retained_group_status`](../runs/val/mmd-r4a-scene-reviewed.json) · [采集源码](../r4a_collect_candidates.py) · [冻结评分 `screen`](../r4a_quality_geometry.py)
- **权重和协议。** 共同初始化实物 SHA-256 为 `85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5`，匹配两个训练 provenance 和缓存。缓存中的训练 provenance 哈希与 Mac 拉回的两份 JSON 逐字节一致；采集器从两个指定新训练目录的 `weights/best.pt` 读哈希并推理。缓存登记的最佳权重前缀分别为 RGBDT `903b8e085833…`、RGB `65b69946728f…`。本机没有这两份最佳权重实物，无法独立重算该两项、核验 checkpoint 的 epoch，或重做前向。除 split 与 weight 的链路，未获得 Windows 当时完整源码和环境快照。当前证据足以支撑固定代理评分。核对过的 split 和候选完整哈希见下方。[两份训练 provenance](../runs/rgbdt/mmd-r4a-fold0-rgbdt/provenance.json) · [RGB provenance](../runs/rgbdt/mmd-r4a-fold0-rgb/provenance.json) · [候选包](../runs/val/mmd-r4a-fold0-candidates.json.gz) · [完整哈希及训练配置](../runs/val/mmd-r4a-fold0-screen/integrity.json)

| 逐图前向 | Q 框数 | E 框数 | 可见异常 |
|---|---:|---:|---|
| RGBDT@1024 | 12,551 | 11,864 | Q/E 无三轮车预测 |
| RGB@1024 | 9,076 | 8,964 | 两侧均有 12 类候选 |
| RGBDT@1152 | 12,186 | 11,126 | 零边长 Q 85 / E 71，Q/E 无三轮车预测 |
| RGB@1152 | 7,954 | 7,740 | Q 有 1 张显式空预测，Q 无三轮车预测 |
| RGB@1024 flip | 8,980 | 8,746 | 两侧均有 12 类候选 |
| RGBDT@1024 flip | 12,558 | 11,885 | Q/E 无三轮车预测 |
| 合计 | **63,305** | **60,325** | 6×162 个完整图像键，0 个漏键 |

逐图逐路无重复 JSON 键或完全重复框，类别和置信值合法，无非有限数、超图像边界超过 (10^{-6}) 的角点或 `max_det=1000` 触顶。零边长输入由原 WBF 预筛跳过，保留记录；这批退化框均在 RGBDT@1152，缓存无法确定在前向或反归一化的哪个环节形成。三轮车对六路整体有原始候选，正式 E 三种方案该类 AP 都为零。六路实际配置为逐图、矩形、FP32、置信度 .001、NMS .70、单标签、无自带增强，flip 显式回映原图。类名加载时与评分器的 12 类逐一核对。[缓存审计 `views`](../runs/val/mmd-r4a-fold0-screen/integrity.json) · [原始 WBF 诊断 stdout](../runs/val/mmd-r4a-fold0-screen/screen.log) · [前向与 flip 实现](../make_results_zip.py)

| 已冻结输入 | SHA-256 |
|---|---|
| reviewed split | `2f81b0167c74afae5fb2ae193dafdd32b49ffa26d9dcd754158fdb5207e9deb2` |
| Fold0 候选 gzip | `1ca05a950e7e4d76febe9fcea157316ce2c50cad157bc026a8573068619161d2` |

## 2. 两套折内检测器的训练质量

| 模型 | 原生 mAP50 峰值 / 轮 | 原生 mAP50–95 best / 轮 | best 时 mAP50 | 末轮 mAP50 / mAP50–95 | 末 10 轮 mAP50–95 均值 | 日志用时 | 最大 reserved |
|---|---:|---:|---:|---:|---:|---:|---:|
| RGBDT | 46.124% / 50 | 24.807% / 37 | 约 44.7% | 44.404% / 20.665% | 21.156% | 0.611 h | 3370 MiB |
| RGB | 39.263% / 38 | 20.668% / 50 | 34.462% | 31.240% / 19.703% | 18.964% | 0.221 h | 3144 MiB |

best 轮为 CSV 的原生 mAP50–95 峰值所指示的轮次，Ultralytics `fitness` 只用该指标，末尾复验分别报告 0.248 / 0.207。末轮拟合过后的额外 best 复验会再触发一次进度回调，60 行 CSV 是完成轮数核对依据。合计 0.832 h 为训练器报告时间，收集六路另用约 85 s。两模型均为 YOLO11s、1024、batch 4、`nbs=16`、workers 2、AMP、seed 0、显式 AdamW `lr0=.000625`、3 轮 warmup、末 10 轮关闭 Mosaic；RGBDT 数据设 7 通道与 RGB 专用颜色变换，两路实际各用 43 张、254 GT 选权重。[RGBDT 逐轮 CSV](../runs/rgbdt/mmd-r4a-fold0-rgbdt/results.csv) · [RGB 逐轮 CSV](../runs/rgbdt/mmd-r4a-fold0-rgb/results.csv) · [训练配置与日志节录](../runs/val/mmd-r4a-fold0-screen/integrity.json) · [checkpoint 写入逻辑](../ultralytics/engine/trainer.py) · [fitness](../ultralytics/utils/metrics.py)

[完整 60 轮曲线](../runs/val/mmd-r4a-fold0-screen/training_curves.png)和两份原始 CSV 可查看所有轮次。表为每十轮均值，平滑后仍保留关键转折。

| 轮次 | RGBDT mAP50 / mAP50–95 % | RGB mAP50 / mAP50–95 % |
|---|---:|---:|
| 1–10 | 18.286 / 10.270 | 16.554 / 9.378 |
| 11–20 | 23.579 / 12.961 | 25.276 / 14.138 |
| 21–30 | 25.561 / 14.068 | 27.492 / 15.829 |
| 31–40 | 36.587 / 18.803 | 32.114 / 17.855 |
| 41–50 | 43.148 / 21.003 | 30.195 / 18.163 |
| 51–60 | 44.294 / 21.156 | 30.724 / 18.964 |

**RGBDT** 在 30 轮后原生 mAP50 明显改善，末 10 轮 mAP50–95 在 20.079–22.211%，相对第 37 轮峰值无持续收益。首轮到末轮训练 box/cls/dfl 分别从 1.498/3.531/1.234 降至 0.932/0.574/0.975。验证的 cls 十轮均值 2.332→1.663，box 1.821→1.696，dfl 1.627→1.565。41–50 到 51–60，val box/dfl 轻微回升、训练 loss 继续下降，提示定位泛化收益已饱和，也可能受早期 Mosaic 强度、单场景波动影响。训练步长和剩余训练损失本身不能诊断欠拟合。

**RGB** 在 31–40 轮 mAP50 均值到 32.114%，之后约 30–31%，mAP50–95 十轮均值继续小幅增至 18.964%，末 10 轮范围 17.802–19.975%。首轮到末轮训练三项 loss 1.537/3.968/1.286→0.913/0.584/0.974，val 三项首十轮均值 1.805/2.404/1.624→末十轮 1.683/1.610/1.540。两路都呈正常下降，无检测到的 NaN/OOM/早停或持续发散，末段存在训练和验证定位 loss 脱钩。RGBDT 的 best mAP50–95 高 4.139 pp。S 的垃圾桶、标志和仅一图一框的三轮车对模态差异影响大，RGB 在 person、animal、bicycle 和 seat 的 best 复验 AP50–95 反而更高。两模型各只有一 seed，S 的稀有类使 best 轮和模态排名都可能波动。[逐轮 CSV 和 best.pt 复验 stdout](../runs/val/mmd-r4a-fold0-screen/integrity.json) · [RGBDT stdout](../runs/rgbdt/mmd-r4a-fold0-rgbdt-logs/stdout.log) · [RGB stdout](../runs/rgbdt/mmd-r4a-fold0-rgb-logs/stdout.log)

**与历史的差距。** 历史 BT1-A/B 同为 60 轮，原生 best 分别为 43.325%、43.525%，验证使用旧 600，不适合与 S 的宏 AP 直接解释为检测能力下降多少。F 仅为原 1400 的 23.86%，也只有原草案 711 张的约 47.0%。按实际 batch 4，每轮 84 批，对应原 1400 图的 350 批。过 warmup 后累积约 4 批，每轮约 21 次对约 88 次更新，完整训练各约 5040 对 21000 个 batch。warmup、学习率和 Mosaic 随 epoch 调度，训练次数相等仍有不同更新预算。排除跨场景关联后，F 和 S 的类别、场景、难度也改变，S 中三轮车、无人机、船都各只有 1 个 GT。较少训练样本及更新步数是可核验的变化，隔离效应、验证分布及估计波动均可能同时发生。缺少同一独立评估集上的全量配方对照，无法分解各因素。[历史 RGBDT CSV](../runs/rgbdt/bt1-rgbdt-yolo11s-1024-b4-60ep/results.csv) · [历史 RGB CSV](../runs/rgbdt/bt1-rgb-yolo11s-1024-b4-60ep/results.csv) · [累积与 warmup](../ultralytics/engine/trainer.py) · [原始分组](../runs/val/mmd-r4a-scene-reviewed.json)

## 3. 冻结评分与对照不变量

A/B/C 均使用现有比赛评分器，按类全局置信排序并逐图一对一贪心匹配，12 类等权，.50:.05:.95 十档，严格召回采样 101 点。原等权 WBF IoU .75、float32 .001 的严格输出阈值、合法框过滤、每图 Top-100 先于 B/C。三个方案回读 8 位小数 TXT 的内存 ZIP，无额外阈值或 cap。额外核对原库 WBF 与 trace 的 Top-100：坐标、类别、顺序及八位小数归档逐图一致。六路按 6 缩放原分时内部浮点乘除顺序导致约机器精度的差异，不影响归档。[评分器](../e05_competition_eval.py) · [融合过滤](../postproc_eval.py) · [归档检查](../make_results_zip.py) · [诊断 `fold_pool.*.trace_vs_library`](../runs/val/mmd-r4a-fold0-screen/diagnostics.json)

Q 产生 7,033 个质心样本、8,914 个备选样本，按 60 个场景组等权。B 是既定两分数各半，C 用固定最多两个原坐标候选，预测增益大于 0 才替换质心。两者沿用九个推理时特征、(alpha=.01) 的标准化岭回归。B 在所有 E 图逐框保留类别、坐标、数量，回读后四档覆盖及其它覆盖切片逐项不变。C 按原固定簇、成员、关键词和置信顺序替坐标，83% 以上的框仍取 A 的质心。[原冻结方案](MMD_R4A_quality_geometry_plan.md) · [参数实物](../runs/val/mmd-r4a-fold0-screen/fit_parameters.json) · [不变量核对](../runs/val/mmd-r4a-fold0-screen/diagnostics.json)

### 十档 AP（括号为 Δ pp）

| IoU | A % | B % | C % |
|---|---:|---:|---:|
| .50 | 39.9208 | 39.9418 (+0.0210) | 40.0467 (+0.1259) |
| .55 | 37.9354 | 37.8647 (−0.0707) | 37.9221 (−0.0134) |
| .60 | 35.7496 | 35.8432 (+0.0936) | 35.5667 (−0.1829) |
| .65 | 32.7890 | 32.9471 (+0.1581) | 32.8413 (+0.0523) |
| .70 | 29.6619 | 29.8842 (+0.2222) | 29.6080 (−0.0539) |
| .75 | 25.8424 | 25.9739 (+0.1316) | 25.4390 (−0.4034) |
| .80 | 21.1087 | 21.2631 (+0.1544) | 20.8493 (−0.2594) |
| .85 | 15.5902 | 15.6161 (+0.0259) | 15.4366 (−0.1535) |
| .90 | 3.0501 | 3.0867 (+0.0366) | 3.0252 (−0.0249) |
| .95 | 0.5444 | 0.5356 (−0.0088) | 0.5569 (+0.0125) |

[正式原件 `cases.*.competition_score.by_iou`](../runs/val/mmd-r4a-fold0-screen/comparison.json)

## 4. B 的重排诊断

B 与 A 的 .50/.75/.90/.95 一对一覆盖完全相同，分别为 496/314/78/19，E 共 660 个 GT。预测质量单独对十档质量标签的 MSE 为 0.023938，原置信度为 0.021500，混合分为 0.021268。混合分与最优同类 IoU 的 Spearman 从 0.4141 升至 0.4153。IoU ≥.75 的 348 个候选中，按类排序 145 个上移、155 个下移，平均位置降低 0.208 pp。混合分在本代理折上的增量主要来自中低 IoU 和部分疏密场景，冻结框内未见稳定的高质量候选提权。[诊断 rank 与正式结果](../runs/val/mmd-r4a-fold0-screen/diagnostics.json) · [覆盖与误差](../runs/val/mmd-r4a-fold0-screen/comparison.json)

## 5. C 的几何诊断

C 换框 793/6920，纯连续同类 IoU 194 改善、142 退化，其余 457 在 1e-8 内无变化。已有 ≥.75 对应的 36 个改框中，13 改善、23 退化，平均 IoU 下降 0.0363，其中 15 个跌过 .75。按离散十档标签统计，44 个改善、59 个退化、690 个不变。一对一覆盖 .50/.75/.90/.95 假设下对应 496/306/78/21，净变化 0/−8/0/+2。几何回归的 MSE 0.001972 对零变化基准 0.001978，只改善约 0.28%。模型更换坐标后破坏了部分原本定位较好的簇。[变化逐类、逐档统计](../runs/val/mmd-r4a-fold0-screen/diagnostics.json) · [覆盖与误差](../runs/val/mmd-r4a-fold0-screen/comparison.json)

## 6. 场景、类别和统计稳定性

| 方案 | mAP50–95 Δ pp · 95% 区间 | AP75 Δ pp · 95% 区间 | AP90 Δ pp · 95% 区间 |
|---|---:|---:|---:|
| B−A | [−0.3541, +0.3239] | [−0.5124, +0.5381] | [−0.1754, +0.1515] |
| C−A | [−0.1977, +0.0038] | [−0.7900, −0.1016] | [−0.2236, +0.1045] |

按 61 个已复核代理场景配对重采样 300 次，三轮车在 117 次、无人机在 41 次、ball 在 27 次、船在 5 次缺失，缺失类沿正式口径记零。逐场景留一分析下，B 的 mAP50–95 增益范围 +0.0033 至 +0.2146 pp，C 为 −0.1088 至 −0.0620 pp。逐类 delta 中 B 的 animal +0.8282 pp、garbage can +0.6012、seat −0.5431，C 的 sign −0.4962、light −0.3159。逐一剔除单类后，B 仍远小于晋级线，C 仍为负。小样本及组表不确定性约束这些区间的解释范围。[配对区间及类别缺失](../runs/val/mmd-r4a-fold0-screen/comparison.json) · [留一场景和留一类原件](../runs/val/mmd-r4a-fold0-screen/diagnostics.json)

## 7. Oracle 边界与处置

冻结相同 E 候选后，GT 排序的 mAP50–95 为 35.5844%，较 A +11.3651 pp。簇内 GT 选框为 26.2871%，+2.0678 pp。历史八路回放中对应 58.9581% 和 51.6919%。这些是给定候选及诊断真值的上限，尚未提供可推理的增益。历史旧 600 与当前 E 的差值混合了模型训练量、强度及场景分布，不能连接成配方增益。[E 诊断](../runs/val/mmd-r4a-fold0-screen/diagnostics.json) · [历史八路回放](../runs/val/mmd-r4a-replay-final/comparison.json)

B 与 C 均未通过冻结门槛，D 和 Fold1 保持未执行。保留质量学习的研究方向，并将当前预算优先用于固定权重跨分辨率、TTA 和重叠裁片，以检验更好的候选是否能变成实际高 IoU AP。此处补记只采用先前已落盘的 CPU 原件。[冻结决策门槛](MMD_R4A_quality_geometry_plan.md)
