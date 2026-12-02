# R32 Astra｜R28-X 与 RGB+IR 亲本的 H600 联合研究

**R31 补充对照：保留 Cross 提案器。** 在原五个场景折内，改用 V12 提案、仍由正常 R6/R7 作证并重新拟合，C 得 **59.054695%**；原 Cross 提案 + RealCredit（D）比 C 高 **0.262074 pp**，配对 95% 区间 **[+0.039476, +0.382103]**。用两路多模态亲本重新排序本身有价值；把同两路亲本也放进提案器，仍有额外收益。不能把两者视作可独立相加的固定增量。

## 1. 去 Cross 消融

同一 H600：600 图、4028 GT、12 类、364 个场景、五折场景隔离。固定 A/B、历史 OOF D 均从原有预测和评分读取并核验 SHA，不重跑检测。V12 的 15 个基础成员 + 冻结四窗 FullLocal-A **完整 pretop** 先做 WBF，再取通过比赛 cutoff 的前 200 框；其 top100 在 600 图上逐框等于历史 V12。H600 归一化六列坐标、亲本身份和 split 与 R31 一致。

| 方案 | mAP50–95 % | AP50 % | AP75 % | AP90 % | AP95 % | Δ A（pp） |
|---|---:|---:|---:|---:|---:|---:|
| A：V12 | 58.550738 | 83.859193 | 63.145573 | 26.488799 | 9.702216 | — |
| B：Cross | 58.915378 | 84.215582 | 63.824881 | 26.777355 | 9.952328 | +0.364641 |
| C：V12 提案 + R6/R7 RealCredit OOF | 59.054695 | 84.341831 | 63.872164 | 27.003663 | 9.880968 | +0.503958 |
| D：Cross 提案 + R6/R7 RealCredit OOF | **59.316770** | **84.453437** | **64.438899** | **27.178268** | **10.490654** | **+0.766032** |

- **排序作用（C−A）**：+0.503958 pp，五折均正（+0.977、+0.098、+0.476、+0.247、+0.157），但场景配对区间 [−0.149876,+0.965207] 跨零。C−B 为 +0.139317 pp，区间 [−0.208199,+0.447385]。
- **在排序头存在时加 Cross 提案（D−C）**：+0.262074 pp，五折 +0.210、−0.053、+0.098、+0.216、+0.384。D−B 为 +0.401391 pp，区间 [+0.061621,+0.673324]。C、D 分别按各自的提案重新计算边际 TP 标签并使用同一架构拟合；D−C 是更换提案分布及其一致拟合的**系统差**，不是冻结同一个头后纯几何的净效应。
- **最终集合**：以同类 GT 独立最大 IoU 衡量（非一对一 TP），C 在 .50/.75/.90/.95 覆盖 **3900/3097/1211/438** 个；A 3901/3081/1209/438；B 3905/3093/1223/447；D 3906/3122/1225/447。C、A 在 .95 的 GT 集合完全相同。D 对 C 的 .95 获/失为 13/4，并不表示两者得到相同的框坐标。
- C 的 120000 行有 4450 行监督目标非零。用 R31 五折、同一 HGB 参数训练的五个头按折保存。**没有生成或评价全 H600 的 C 部署头。** C 不取代 D。

Windows `c-01` 退出 0，62.797 s、峰值工作集 791 MiB，`BelowNormal`、三个数值运行库均为 2 线程、workers=0、未导入 torch。stderr 保留历史源的 WBF 零面积裁剪框警告。原件：[预测身份与评分](evidence/r32_astra/study/c-01/evidence/scores/C.json)、[配对区间、折/类/覆盖](evidence/r32_astra/study/c-01/evidence/paired.json)、[五个头身份](evidence/r32_astra/study/c-01/evidence/training/C.json)、[执行身份](evidence/r32_astra/study/c-01/evidence/execution.json)、[原始日志和退出码](evidence/r32_astra/study/c-01/logs/)。

## 2. X 准入、矩阵与停止约定

Windows 任务 `MMD-R32-Astra-Study-x-01` 在 SSH 断开后独立等待 R28 `managed/complete.json` 和两个完整 `*-score-output/report.json`；只在 train、collect、native_score、score 的对应完成标记一致且退出 0、分榜报告/检查点/候选/600 图覆盖核验后开始研究。不会读取训练中的 checkpoint 来抢跑。方案在读取 X 分数前写入 [`r32_astra_config.json`](../r32_astra_config.json) 和 [`r32_astra_x_config.json`](../r32_astra_x_config.json)。

1. 对 **Final、Best 分开**，复用 V12、Cross、D，测试 `V12+X4`、`Cross+X4` 以及在 `Cross+X4` 前 200 上的两种 RealCredit：**R31 逐折头迁移**、**同折同超参数重新拟合**。两个固定融合均将 X 放在最后，使用原类内 NMS .70；全局 WBF .75。`V12` 的四窗槽位若直接换为 X，全配方即 R28 已测的 `V10 replace_W4`，不把同一候选再算成新的 V12 或重复运行；Best + Final 不混用。
2. 单个新机制 `TriCredit-Final`：在同一 Final 提案、同一标签、同一算法上，让正常 RGB X **也参与最终选框作证**。R6、R7、X 顺序追加各 12 个容量受限作证特征；与 32 特征的同分布 `Refit-Final` 直接对照。以原定 Final100 作为唯一新机制终点，不另开 Best 或参数搜索。
3. 对每一臂保存五项分数及预测 SHA、相对各基准的场景配对 bootstrap（同 R31 的 300 次、seed 20261124）、五折和类别差异、最终 top100 覆盖。两份 X 的原始逐 GT 命中与同一 R29 历史池 + 全四窗 accepted 池及 R6/R7 比较，区分 X 独有、R6/R7 独有、双方交叠，以及 X 独有 GT 在各最终列表的覆盖。几何命中不是 AP，也不能做单框来源归因。
4. 学习头由 OOF 输出作比较；若选择重新拟合型候选，再单独使用全 H600 拟合一个部署头，不用其对 H600 自评分。约 +0.1 pp 或明确低成本互补为比赛决策参考，不是科学显著性阈值。预设近似并列优先迁移/Final；最终比赛选择还取决于能否按冻结身份取得所有亲本。

**读取任何 X 分数前的资源性增补：** 因生产端缺少两份 Route2 权重，另设唯一可执行对照 **LocalCredit-Final**。只用 `V12+XFinal add4` 的 200 提案，以 V12 的第一个原生 `a1024` 及 NMS70 后的 XFinal 两路作证。第一路即 `F1/a1024`（原 `members.a1024.predictions`，standard 1024、不翻转，YOLO11s RGBDT，checkpoint `d83f2c95…162de2bf`），在 V12 生产成员规格里也是索引 0；已经 YOLO 类内 NMS .70，直接用 `per_v12[0]`，不再做 NMS。它提供实际 IR/深度观测，不用零 IR 或 RGB 代替。此臂在自己的提案分布和特征上新拟合五个 OOF 头；没有迁移 R31 头。与 `V12/F​​inal固定/Best固定/Cross/D` 比较，不做 LocalCredit-Best。队长确认资源限制时，Windows complete 标记尚未出现。最终登记的矩阵配置 SHA-256 `305dc0f48ac1518f8ba785f3ab4fdbf5663d39a09fb7a9e707b3ab82c364128f`。

## 3. 生产复用接口

以一张图的 `Box(category, normalized_xywh, confidence)` 原生候选为输入。V12 的完整成员顺序、权重见 [R31 build](evidence/r31_astra/build.json)；RT/DEIM/F/新增亲本的 NMS 分别按原协议，FullLocal-A 是已准备好的增强成员，不再截一次 top100。组装 `per_v12`，`n6=R.nms(raw6,.7)`，`n7=R.nms(raw7,.7)`，`nx=R.nms(rawX,.7)`。同一组 `n6/n7/nx` 同时供融合与作证，**不要二次 NMS**。

| 生产接口 | 对一图的操作（按此顺序） |
|---|---|
| V12+X4 | `submit(fuse(per_v12+[nx], .75, v12_weights+[4]),0)`；没有 R6/R7 依赖 |
| Cross / Cross+X | `fuse(per_v12+[n6,n7], .75, v12_weights+[.5,.5])`；加 X 时在两路后加 `nx`、权重 4。固定版本直接 `submit(fused,0)` |
| RealCredit（32 特征） | `rows=r32_astra.pretop(fused)`；`X=r32_astra.features(rows,n6,n7)`；空列表直接输出 `[]`，否则 `r32_astra.rerank(rows, head.predict(X))` |
| TriCredit（44 特征，仅 Final 研究臂） | 前 32 列完全相同；在右侧追加 `r31_astra.credit(rows,nx)` 的 12 列，整体转 `float32`。同一输出公式 |
| LocalCredit-Final（32 特征） | `rows=pretop(fuse(per_v12+[nx],.75,v12_weights+[4]))`；`X=features(rows,per_v12[0],nx)`；`rerank(rows, head.predict(X))`。12 列第一来源固定为原 a1024、12 列第二来源为 XFinal，仅用本臂全量部署头；空列表输出 `[]` |

精确列顺序（从 0 计）：`原置信度`、`原0基排名/100`、`ln(归一化宽)`、`ln(归一化高)`、`与前方同类框最大IoU`、`该前方框分数（IoU为0则0）`、`前方同类IoU≥.5的数量`、`所有同类IoU≥.5的邻框数量（剔除自身）`，共 8 列。每来源 12 列由 `.50/.75/.90/.95` 依次展开；每阈值再顺排**无限使用最佳 `IoU×亲本置信度`、尚未使用的最佳、二者之差**。按原提案顺序分配；已用观测在同一来源/阈值内不能再次分配。只有同类框参与匹配，`argmax` 并列遵从原数组顺序。按照有效且 `confidence > float32(.001)` 稳定降序取至多 200；重排分数 `sqrt(原置信度 × clip(效用,.001,1))`，不改坐标，再按冻结 cutoff/top100 输出。sklearn 1.7.2、joblib 1.6.0；只反序列化经过冻结 SHA 校验的头。

R31 D 全量头：Windows `runs/research/mmd-r31-astra/models/RealCredit-full.joblib`，SHA-256 `de8913d3781816ebd0369246bd9c7cbafada08d15304b01ab189a5f2dff4fc78`；此头同时是 R32 **迁移**路线的部署身份，不是 H600 的折头。R32 全部分数均是历史 H600 比赛代理。场景区间条件于现有固定预测，未对检测器训练种子、H600 反复选型或 Best 选轮做校正；此处不产生官方线上成绩。亲本是否到位及赛规，见[专项准入](evidence/r32_astra/production_admission.md)。
