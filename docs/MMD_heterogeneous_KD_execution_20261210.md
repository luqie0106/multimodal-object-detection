# 异构响应 KD 正式链与三轮配对合同（2026-12-10）

主教师冻结为 **C4 Final100 EMA + ECDet-X Final50 EMA**；学生为 **DEIMv2-X RGB-only Final60 EMA**，SHA `20c9039fcb23301f96a09cf732021dc6320163c7b8f7eaf26fae11874b4077e1`。LT Final72+C4仅保留替代，不自动切换、生成第三教师缓存或启动第二套训练。[教师决策与边界](MMD_KD_teacher_decision_20261210.md)

用户提供的生产结果记为：V37 dual22 RGB4 ECDet2=60.4、V36 dual22 RGB2 ECDet2=60.3、P2/P3/P4/P13/P23+ECDet2分别60.5/60.3/60.4/60.5/60.4%。P2、P13并列最佳。这些仅记录生产表现，未用于教师、训练阈值或融合配方选择。本次无Test1000读取、推理或提交；无GPU任务、依赖安装、ECDet重训、新亲本或激活研究。

## 配对合同

以[protocol.json](../research/heterogeneous_kd/protocol.json)为机器合同。两臂同一母体EMA严格初始化、fresh AdamW；batch2、accumulate1、1024确定性PIL bilinear原图视图。关闭flip/Mosaic/MixUp/CopyBlend/crop/photo jitter；RGB unit-range输入由学生内部ImageNet归一化。DINO trunk冻结、BN统计锁定，BN affine维持两臂一致。原生MAL/FGL/DDF/aux/DN保留，matcher absolute epoch99。BF16前向、FP32所有关键损失，GradScaler禁用。只允许成功optimizer后更新EMA。

每臂固定3epoch/2100更新，seed20261209，lr1e-5、前100更新线性warmup（首更新1e-7）、后恒定；norm/bias wd0、其他1.25e-4，clip .1。EMA从母体复制，updates0、decay.999/warmups200。连续Final EMA为主，raw不择优，不回载Best。普通臂训练、导出、评分、固定池评价、归档全部完成后，再启动KD臂；工程失败停止链，导出失败只复用Final重导出。

此筛查是独立实验。未来20epoch方案必须另冻调度与相同母体配对，不能直接把3epoch结果当作可无偏续到20epoch。轮边界恢复与GPU后向有界非确定性分开陈述，不承诺任意长度逐比特轨迹。昨日attempt07 `admission_passed=false`及恢复诊断原样保留。

## 监督与停止门

缓存先完整验证Train1400集合、图像和标注SHA、类序、同视图像素SHA、原生query及完整类别响应；H600候选不进入训练。教师家族由冻结实际资产派生，拒绝重复模型、重复缓存或家族交换。C4/ECDet pred_logits语义按实际源审计，使用归一化独立sigmoid的条件响应，不冒充跨架构已校准softmax或FDR分布。

沿用GT桥接、same-class Hungarian一对一、教师IoU≥.50、跨家族框IoU≥.70、等票共识，教师detach。相对学生IoU优势>.02及框空间代理梯度同向后，增加L1+GIoU、条件响应KL及GT测得质量下界；分母固定全匹配GT，空目标不放大监督。此门不保证参数空间无冲突，真实分类和回归头梯度分开报告。

以下是本轮预声明的停止门，不从H600拟合：完整Train1400两家族几何共识≥全部GT的10%，其中具备真实完整响应者≥80%；第一完整epoch实际几何接受≥匹配GT的1%，接受几何中响应接受≥80%。记录每类、尺度、每家族与拒绝原因。第一epoch覆盖未过则停止，不降门槛、不自动换教师。梯度为零、非有限、更新/EMA错计、数据或缓存身份不符立即失败。若epoch诊断的box梯度cosine中位数<−.2且加权KD/native norm>1，停止；单步负cosine不等于科学阴性。

科学筛查主指标为KD−普通续训的Final EMA H600 mAP50–95。继续研究门：ΔmAP≥+.10pp、AP90/95均不降、当前ECDet固定池ΔmAP≥0、历史池≥−.05pp，且覆盖/梯度/资源门满足；普通续训较母体下降>.5pp则配方不进入长训。需报告AP75、逐类、原图尺度残差、共享误差、场景配对不确定性和计算成本，跨零区间不能描述为稳健增益。门未过结束筛查，不自动长训；即使全过也仍需用户另批。

## 固定池评价

历史 `V36-dual22-addRGB2` 与当前 `V36-dual22-addRGB2-ECDet2`，各自仅同权重替换RGB2槽，原C3/C4/R45/ECDet、总权重、tau/NMS、冻结OOF头不变。选择依据是已存H600合法无Full同上下文对照，未使用线上分数决定池、配方或权重。

[fixed_pool.py](../research/heterogeneous_kd/fixed_pool.py)复用原`C.predict`，不重写WBF/质量头。两池母体8图原样回放及同权母体替换均精确一致，天选CPU退出0；[小型回执](evidence/heterogeneous_kd_20261210/pool_cpu_check.json)。这验证接线，非新KD全量评分。历史资产的零面积框warning保留，未修改旧候选或清洗冻结池。

## 预算和授权边界

两教师各单视图原生300×12响应+300×4框FP32为25.63MiB数值负载，另有query ID/每图SHA/索引；两库磁盘预留150MiB，不存全1400RGB数组（那将约4.1GiB/视图）。缓存流式按图生成、校验SHA后复用完成项，不因后段失败重算已有项。

C4昨日8图warm forward约.125s/图，1400图约175秒外推。ECDet已有600图BF16导出wall33.657秒，线性外推1400约79秒；缓存FP32/预处理/完整响应路径不同，不能把79秒当本次实测。暂给C4/ECDet各10分钟端到端预算（合计20分钟），超过即停并保留分片重新估算，不自动重跑。显存规划≤6.5GiB，主机MemAvailable≥6GiB、PSI≤1、单任务MemoryMax6GiB/Swap0；实际ECDet缓存峰值待GPU准入。

3epoch两臂按母体历史约.30秒/update，纯训练约21分钟；含KD额外匹配、保存与两次600图导出及CPU池评分预留45–60分钟，非新测量。首个真实epoch必须按实际吞吐重估。检查点与Final/日志每臂磁盘预留5GiB，配对预留12GiB；已有母体/教师权重不重复复制。

P1候选流失机制延期。本次不追271个机会、不做新Oracle或融合搜索，优先交付P0实际执行链和最小GPU授权命令。

## 断网前工程状态（04:10 UTC）

本轮紧急截止下仅部署CPU验证，不启动GPU缓存。用户已条件授权完整C4+ECDet缓存，但生成器的必要实际验证尚未通过，条件未满足。`offline_cpu.sh` 在独立systemd服务中执行新增身份/响应负控、正式入口CPU普通臂一更新/轮的保存与轮边界恢复、各教师CPU一图生成器检查；任一失败立即停止，已完成阶段不重跑。它绝不会启动GPU任务。

P0-A与P0-C已冻结；P0-B代码已落盘，实际CPU和GPU准入尚未通过，不能称正式训练就绪。package-a因漏打包audit源码失败，package-b因源码归档常量引用错误失败，两者保留；后者已修复。当前源码已修缓存reader接口、缓存分片资产绑定/重复拒绝、响应argmax一致性、恢复绕过覆盖停止门，并实现独立Final导出；活动教师源码逐文件归档验证已补，但未实测。完整1400缓存/覆盖门、BF16新正式路径、轮边界真实恢复、4图导出和600评分仍需回执确认。P1延期。

续接从最终部署的`CPU结果/stage.txt`、各阶段exit_code和stderr开始，只修首个失败阶段，不重启已通过的检查。完整命令与最终SHA/服务状态以本轮`HANDOFF_20261210.md`及机器交接回执为准。
