# R47 RGBIR干预进入V35–V38冻结no-Full代理评分

本报告复用R47 Final100在天选CPU上缓存的H600 actual/off8/off16/off32/biasfix候选；不重跑模型、不拟合头、不搜权重。R44现有19路基础候选、C3/Best/C4、冻结32/35维逐折OOF头与源权重被固定。每个版本对五臂逐一评分，Top100仍按冻结R44池契约生成。完整逐类AP、逐阈值AP、Recall诊断、Top100 GT高IoU新命中/损失及逐图候选预测SHA见机器报告和评分JSON。

## 结果

AP数值均为百分比，delta为百分点。‘原冻结proxy delta’对照R44 adaptation中对应亲本的scene-fold OOF输出；它包括R47 donor与历史GPU缓存来源之间的数值差异。V35/V38把Final100 donor放进Best槽，不能解读为其正式Best生产候选收益。

| 版本/槽 | arm | mAP50–95 | AP50 | AP75 | AP90 | AP95 | Δ同CPU actual | Δ原冻结proxy | Top100 IoU.90 新/失 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V36 Final2 | actual | 59.9846 | 85.1104 | 64.6722 | 28.3955 | 9.2853 | +0.0000 | +0.0012 | — |
| V36 Final2 | off8 | 59.9971 | 85.0613 | 64.6969 | 28.3702 | 9.3971 | +0.0125 | +0.0137 | 1/8 |
| V36 Final2 | off16 | 59.9430 | 85.1169 | 64.4105 | 28.3165 | 9.2817 | -0.0416 | -0.0404 | 1/10 |
| V36 Final2 | off32 | 59.9264 | 84.9769 | 64.5620 | 28.4110 | 9.4293 | -0.0582 | -0.0570 | 2/7 |
| V36 Final2 | biasfix | 59.9986 | 85.1212 | 64.6801 | 28.4584 | 9.2848 | +0.0141 | +0.0153 | 1/1 |
| V37 Final2 | actual | 59.9484 | 85.2283 | 64.5687 | 28.3189 | 9.1669 | +0.0000 | +0.0014 | — |
| V37 Final2 | off8 | 59.9768 | 85.2135 | 64.6390 | 28.2948 | 9.2355 | +0.0284 | +0.0298 | 1/8 |
| V37 Final2 | off16 | 59.9274 | 85.2692 | 64.3246 | 28.2708 | 9.1453 | -0.0211 | -0.0197 | 1/10 |
| V37 Final2 | off32 | 59.9057 | 85.0828 | 64.5024 | 28.3271 | 9.2632 | -0.0427 | -0.0413 | 2/6 |
| V37 Final2 | biasfix | 59.9621 | 85.2361 | 64.5861 | 28.3821 | 9.1692 | +0.0137 | +0.0151 | 1/1 |
| V35 Best donor | actual | 59.8126 | 85.1044 | 64.2452 | 28.1691 | 9.0672 | +0.0000 | +0.0056 | — |
| V35 Best donor | off8 | 59.9062 | 85.0963 | 64.7487 | 28.2692 | 9.0664 | +0.0936 | +0.0992 | 12/15 |
| V35 Best donor | off16 | 59.8938 | 85.1673 | 64.4377 | 28.2620 | 8.8590 | +0.0812 | +0.0867 | 10/14 |
| V35 Best donor | off32 | 59.7834 | 84.9482 | 64.7783 | 28.1322 | 9.0911 | -0.0292 | -0.0236 | 5/8 |
| V35 Best donor | biasfix | 59.8491 | 85.1188 | 64.2722 | 28.2524 | 9.0879 | +0.0365 | +0.0421 | 2/1 |
| V38 Best donor | actual | 60.0617 | 85.1527 | 64.4118 | 28.7949 | 9.4859 | +0.0000 | +0.0362 | — |
| V38 Best donor | off8 | 60.0965 | 85.1101 | 64.5111 | 28.7346 | 9.4880 | +0.0348 | +0.0710 | 4/10 |
| V38 Best donor | off16 | 60.1038 | 85.1097 | 64.4654 | 28.8303 | 9.4547 | +0.0421 | +0.0783 | 5/8 |
| V38 Best donor | off32 | 59.8948 | 84.8520 | 64.3995 | 28.7833 | 9.4229 | -0.1669 | -0.1307 | 3/6 |
| V38 Best donor | biasfix | 60.0864 | 85.1533 | 64.4183 | 28.8003 | 9.4828 | +0.0248 | +0.0609 | 2/2 |

## R47 Final100 H600结果

R47原实验将Final100候选替换进旧V30 no-Full池的Best4槽，C4保持4；这不是下方V35–V38配方。AP为百分比，delta为百分点。IoU唯一覆盖按GT最大同类IoU统计，不代表预测身份或一对一Recall。

| R47 arm | 单模型 mAP50–95 | V30池 mAP50–95 | 池 AP50 / AP75 / AP90 / AP95 | Δ池 mAP vs actual | LOO IoU.90 raw→NMS→final100 | LOO IoU.95 raw→NMS→final100 |
|---|---:|---:|---|---:|---:|---:|
| actual | 54.7616 | 59.7439 | 85.0795 / 63.7666 / 28.1383 / 9.3975 | +0.0000pp | 46→29→1 | 21→8→2 |
| off8 | 54.7861 | 59.8462 | 85.1455 / 64.1071 / 28.2030 / 9.3689 | +0.1024pp | 40→25→1 | 20→6→2 |
| off16 | 54.6708 | 59.8275 | 85.1663 / 63.8940 / 28.2327 / 9.1763 | +0.0836pp | 43→24→1 | 14→3→2 |
| off32 | 53.4504 | 59.6653 | 84.8842 / 64.1518 / 28.0739 / 9.4484 | -0.0786pp | 47→27→1 | 24→8→2 |
| biasfix | 54.7412 | 59.7961 | 85.1152 / 63.8031 / 28.2036 / 9.4203 | +0.0522pp | 47→29→1 | 24→10→3 |

R47各arm 12类AP和单模型完整AP见机器结果。旧V30池mAP变动落在−0.0786至+0.1024pp；新增IoU.90候选经NMS后多未进入Top100融合覆盖。完整数据和score SHA见[已提交R47 reviewed-results](evidence/spatial_rgbir_20261207/r47-reviewed-results.json)。

R47 actual与历史候选的600图匹配回执见 [parity JSON](evidence/spatial_rgbir_20261207/r47-actual-parity.json)：双方各179,956行，其中179,453同类匹配，503行未匹配；已匹配中位IoU为0.999920。首个固定样本原生输出与插桩actual maxdiff=0；跨后端候选近似相似不等于完整H600同后端重导出逐框复现。

本轮固定修复和单尺度关闭配方在V36/V37强池未显示稳定改善；这不否定其他IR侧路修复或训练路线。V35/V38 Final100 donor放入Best槽，只作候选敏感性诊断。

## 复现边界与资源

天选Linux任务unit为`mmd-spatial-r47-pool-20261207-attempt02.service`，开始UTC 2026-12-07T04:17:29.209484+00:00、结束UTC约2026-12-07T04:41:37.388263+00:00、exit=0，评分用时1446.9s，峰值RSS 1348.5MiB，数值线程1、CPU亲和6、nice19。数据、完整预测与日志保存在TX路径`runs/ops/spatial-r47-pool-20261207/attempt-02/`；Mac保留小型日志、回执、摘要JSON和完整AP结果。

本轮未做R44固定8图预测逐框重放检查，因此pool construction的独立exact replay为NOT RUN。

R45保持active train；守护采样到的5-step更新中位约30.12–30.14秒，启动基线中位30.07秒，观察到的单步间隔最高30.28秒，MemAvailable最低约8.25GiB，评分峰值RSS为1,380,868KiB（1348.5MiB）。守护未暂停任务；这些观测不证明吞吐没有因果影响。

未计算bootstrap置信区间，未执行Best79完整H600干预臂。V35/V38不存在同源Best79完整H600干预，所以Final100 donor结果只作槽位敏感性诊断。

## 机器证据

- [20臂评分JSON](evidence/spatial_rgbir_20261207/r47-strongpool-20arms.json)和[基准对照/分析JSON](evidence/spatial_rgbir_20261207/r47-strongpool-analysis.json)保留完整overall/per-class AP、AP50/75/90/95、同CPU配对delta、原冻结proxy delta、Top100 coverage/recall计数、源/预测SHA；[R47 parity JSON](evidence/spatial_rgbir_20261207/r47-actual-parity.json)记录CPU/GPU候选匹配摘要。上述JSON不包含预测框或GT图像。
- TX保留逐arm预测JSON与stdout/stderr、monitor和complete回执：`/home/luqie/projects/mmd/runs/ops/spatial-r47-pool-20261207/attempt-02/`。本机小型回执位于`runs/ops/spatial-r47-pool-20261207/attempt-02/`。attempt01解释器路径失败exit1的日志也在`runs/ops/spatial-r47-pool-20261207/attempt-01/`保留；未计算任何评分。
- R44原始noFull比较输入：[adaptation evidence](evidence/r44_production/adaptation.json)，sha256 `18fbf9c47c894ae4ef7f7d6bb39db07880850089e4e677e4349ed36a1e48eb33`。
