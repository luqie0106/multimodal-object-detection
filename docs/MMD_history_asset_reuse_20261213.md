# 历史资产再利用：有界生产验证（2026-12-13）

基于 `origin/main@e7ac7a4`。参照为 P13-swap3 原包（榜分 60.6%，ZIP SHA 前缀 `dad0e85d`）；SAM33/SAM50 两份 61.0% 的包留存，**不是下面无 SAM 模型追加的直接对照**。本轮判断的是已存在资产的比赛使用价值，不改写任何历史科研裁决，不用 Train2000 重叠的 H600 作为独立验证，不使用测试标签或新训练。

## A / B：同位置、同权重分开验证

只在同一个 P13-swap3 母池尾部单独追加一个 WBF 权重 2 的新流，未同时追加其他实验臂；母池总权重从 46.5 到 48.5，原生补框分母同步。原 RF Full、C4 Full（WBF 和原生流）、ECDet Full、R45 的两条流不替换；其余沿用冻结生产链（成员 NMS .70、WBF .75、TransferExpanded、质量 NMS .90、Top100）。

历史训练及评分回执的有效对照为：DEIMv2-X RGB-only Final60 原学生 H600 55.972146%，同起点普通续训三轮 55.735172%，异构 KD 三轮 55.664821%。天选真实训练文件 `paired-3ep-ca0979d-20261210a/ordinary/final-ema.pth` 和 `paired-score-recovery-ca0979d-20261210d/kd/final-ema.pth` 分别为 `878977a8…`、`357cea8f…`；两臂各 2,100 次更新，最终配对恢复退出 0，并非 native admission 权重。普通续训与 KD 的同槽差用于区分续训共有变化和蒸馏臂差异；与原学生的差用于识别“做了续训”本身是否值得。即便上线相对排序有变化，也不是可泛化的蒸馏训练结论。

另保留 **一份**缓存直用的 RPSB RGB+IR Final60 同槽对照。在旧 `V38-dual44` 上，追加权重 2 的 H600 mAP/AP75/AP95 分别 +0.0745/+0.5096/+0.0453 pp，AP90 −0.1598 pp，效果弱且不一致；这一历史池并非现用三 Full + ECDet Full 的池。走真实 learned gate，门很弱，不能把差异直接归因于 IR。原学生和 RPSB 均复用各自已存在、同身份的 Test1000 候选。

## C：SAM33 几何不动，单次置信度保守校正

不重开原 SAM 强度扫描，不用 SAM 自评分。复用原始检测框作为相同 prompt，由已有缓存取同一个 SAM bbox：设两框 IoU 为 q，将原置信度 s 改为 `s − 0.20 × max(s − 0.001, 0) × (1 − q)`；空掩码原分，按新分稳定排序，不重做 NMS 或 Top100。新输出逐图保留已上线 SAM33 的类别、坐标及成员，变化仅来自置信度及其排序。

预先冻结规则后，在两套旧无 Full H600 代理各只验证一次：P13 总 mAP −0.00120 pp，AP50/75/90/95 分别 +0.04056/+0.03654/+0.01857/+0.06084 pp；P2 总 mAP −0.0703 pp，两个代理中的 light 都约 −0.6 pp。P13 方向有弱信号，但折内 AP 与汇总 AP 不等价，不称为稳定涨分。低成本仅生成一份比赛候选，不再调度扫描。

CPU 代理 7.46 秒、生产 3.99 秒、峰值约 164 MiB，退出 0，GPU 或新模型前向均为零。对原版的 1,000 份 TXT 先全部精确重放；新包逐图保留全部 99,978 个框的类别和坐标，99,963 个置信度有变化，15 空掩码原分。已同步 Mac `~/Documents/mmd/runs/production/historical-sam-consistency-20261213/delivery/P13-swap3-SAM33-Agree20/results.zip`。ZIP SHA-256 `d05dc4d4adef491d44f687dcb5e2a7b679e654a889246cefd35f0779a6c20f62`，Mac SHA/CRC 通过。未代提交，线上结果待回执。

[冻结配方](evidence/history-reuse-20261213/sam-agree-frozen.json) · [代理对照](evidence/history-reuse-20261213/sam-agree-proxy.json) · [执行回执](evidence/history-reuse-20261213/sam-agree-produce.json) · [实现 e96f05a](https://github.com/luqie0106/multimodal-object-detection/tree/e96f05a97d589950ec25da3c7148e3c9d9dc6e1f/research/sam_consistency_20261213)。

**线上更新（北京时间 13:41）：61.2%。** 用户报告唯一已交付的 Agree20 包提交成功，较未经本次调分的 SAM33 61.0% 增加 0.2 pp。保留 Agree20 为当前榜单最佳，SAM33/SAM50 与原 60.6% 均保留回退。不把这次线上结果归纳为 SAM 一致度在未见数据上有稳定增益，不继续扫这一规则的系数。[线上回执](evidence/history-reuse-20261213/sam-agree-online.json)。

## 同槽模型包交付

[正式训练与历史评分回执摘录](evidence/history-reuse-20261213/model-selection.json) · [冻结模型配方](evidence/history-reuse-20261213/model-frozen-plan.json) · [隔离实现 99fbbcd](https://github.com/luqie0106/multimodal-object-detection/tree/99fbbcd4c4b6ba045916d1d02845c758f31c3343/research/kd_production_20261213)。另两套旧强池，KD 相对普通续训合计 mAP 差分别为 −0.01027、−0.00553 pp；小差距不足以证明可泛化的负作用，但未能支持再做 KD 训练，故本轮只复用成品。

Mac 交付目录：`~/Documents/mmd/runs/production/historical-kd-20261213a/delivery/<配方>/results.zip`。均未代提交。每个模型包都无 SAM，配对仍用 60.6% 的 P13-swap3，61.2% 只作当前榜单比较。

| 配方 | 候选来源 | 交付验收 | 实际线上 |
| --- | --- | --- | --- |
| [P13-swap3-RGB60x2](evidence/history-reuse-20261213/P13-swap3-RGB60x2.json) | 原始学生，复用缓存 | 1,000 TXT / 99,954 框，SHA `11803a54698e` | [60.7%](evidence/history-reuse-20261213/model-online.json) |
| [P13-swap3-RPSB60x2](evidence/history-reuse-20261213/P13-swap3-RPSB60x2.json) | RGB+IR 历史亲本，复用缓存 | 1,000 TXT / 99,957 框，SHA `7b8755176a9e` | [60.7%](evidence/history-reuse-20261213/model-online.json) |
| [P13-swap3-KD3x2](evidence/history-reuse-20261213/P13-swap3-KD3x2.json) | 正式 KD Final EMA，唯一一次导出 | 1,000 TXT / 99,952 框，SHA `a3bba2c9f953` | [60.7%](evidence/history-reuse-20261213/model-online.json) |
| [P13-swap3-Ord3x2](evidence/history-reuse-20261213/P13-swap3-Ord3x2.json) | 普通续训 Final EMA，唯一一次导出 | 1,000 TXT / 99,952 框，SHA `0c3073fb214b` | [60.7%](evidence/history-reuse-20261213/model-online.json) |

四份包均在 Mac 独立核验 SHA、CRC、1,000 份 TXT 及每图 Top100；KD/普通虽然总框数相同，却没有一份 TXT 字节相同，并非重复用同一缓存。两臂各 1,000 图、各生成 299,987 条原生候选，GPU 进程分别 318.76/322.72 秒，峰值各 433.94 MiB allocated；原始学生/RPSB 不再前向。四臂 CPU 融合共 780.37 秒，峰值 RSS 5,248 MiB；均退出 0。[资源与跨机交付回执](evidence/history-reuse-20261213/model-execution.json)。

历史翻转未复活：旧生产 60.3% 低于 60.5%，缓存的 ECDet/C4 属于历史亲本，不能等价用于当前 Full。旧 ECDet Final150、C4 Train1400 Final120 已有单槽线上 60.2%/60.3% 实测，不优先于本轮同槽缓存尝试。不将这些决定外推到所有翻转、多模态或长训设置。

四套无 SAM 都为 60.7%，高于对应共同底池 0.1 pp；显示精度下没有蒸馏独有收益或 IR 独有收益证据。相同分数不等于相同框、置信度或叠加反应。不重启训练。

## 追加许可：四个合格池使用固定 SAM33 + Agree20

按用户北京时间 13:51 的追加条件，四套裸包均达到 60.7%，全部入选。沿用现有 61.2% 的模型、S2 门、33% 和 Agree20（0.20、分数下界质量分量 0.001、空掩码不降分），不重新拟合、不扫参。逐图以完全相同的原图像素 XYXY 复用旧几何；未命中的提示按同图精确去重后一次提取，并逐池保存对齐缓存。老 61.2% 资产和所有更早回退资产保留。

[冻结计划](evidence/history-reuse-20261213/model-sam-agree-plan.json) · [执行实现 2518285](https://github.com/luqie0106/multimodal-object-detection/tree/2518285/research/historical_sam_agree_20261213)。

四套均已完成离线生产并同步 Mac：`~/Documents/mmd/runs/production/historical-sam-agree-20261213/delivery/<配方>/results.zip`。同实现 CPU 逐字节复现原 61.2% 包 1,000/1,000 TXT，四个裸包也各自重放 1,000/1,000。真实提取共编码 1,000 图和 187,486 个去重后未命中旧缓存的提示，599.08 秒，峰值 reserved 3,742 MiB，GPU 已释放、退出 0。缓存含逐框几何与一致度（约 48 MiB，未提交 Git）；不同提示无误复用。逐包所有类别、框数与裸包一致，未重排以外地新增/删除候选，Mac SHA/CRC 均通过。

| 配方 | 复用精确旧提示的行数 | ZIP SHA 前缀 | 实际线上 |
| --- | ---: | --- | --- |
| [RGB60 + SAM33 + Agree20](evidence/history-reuse-20261213/P13-swap3-RGB60x2-SAM33-Agree20.json) | 51,351 | `e40c3a7ba34e` | [61.1%](evidence/history-reuse-20261213/model-sam-agree-online.json) |
| [RPSB60 + SAM33 + Agree20](evidence/history-reuse-20261213/P13-swap3-RPSB60x2-SAM33-Agree20.json) | 50,949 | `433d10aefb82` | [61.2%](evidence/history-reuse-20261213/model-sam-agree-online.json) |
| [KD3 + SAM33 + Agree20](evidence/history-reuse-20261213/P13-swap3-KD3x2-SAM33-Agree20.json) | 54,048 | `12aaae7c074c` | [61.1%](evidence/history-reuse-20261213/model-sam-agree-online.json) |
| [普通续训 + SAM33 + Agree20](evidence/history-reuse-20261213/P13-swap3-Ord3x2-SAM33-Agree20.json) | 54,121 | `eb96436fab34` | [61.1%](evidence/history-reuse-20261213/model-sam-agree-online.json) |

[完整重放](evidence/history-reuse-20261213/model-sam-agree-preflight.json) · [几何提取回执](evidence/history-reuse-20261213/model-sam-agree-extraction.json) · [Mac 验收](evidence/history-reuse-20261213/model-sam-agree-mac-qa.json)。本轮没有提交比赛平台、重跑检测器、开启新训练、调整任何系数或使用付费资源。

**线上更新（北京时间 14:06）：** RPSB60 为 **61.2%**，追平原最佳；RGB60、KD3、普通续训均为 **61.1%**。相对各自 60.7% 裸包分别上涨 0.5 / 0.4 / 0.4 / 0.4 pp（RPSB / RGB / KD / 普通）。该结果只支持区分固定生产配方，不能把 RPSB 的 0.1 pp 优势归因于 IR，也不支持 KD 特有增益。保留原 61.2% 主包与 RPSB 同分备选，不追加试验。

## RPSB 单包：SAM50 + Agree20

按后续单次授权，仅将 61.2% 的 RPSB 备选包的 S2 坐标介入量从 33% 提至 50%；融合、S2 门及 Agree20 不变。复用逐框几何与一致度，CPU 先将 RPSB SAM33 的 1,000 张 TXT 逐字节重放，再生成 SAM50。Mac 验收 1,000 张、99,957 框，类别、置信度、框数及顺序均不变；ZIP SHA 和 CRC 一致。正式回放 4.86 秒、GPU 0、退出 0；初次调用的旧强度助手不接受 50，使用已验证的 SAM50 插值写法修正，未产生或提交失败包。两份 61.2% 与其他回退资产均保留。

Mac 路径：`~/Documents/mmd/runs/production/rpsb-sam50-agree20-20261213/delivery/P13-swap3-RPSB60x2-SAM50-Agree20/results.zip`。SHA 前缀 `9343426d2f01`。用户回报[线上 61.1%](evidence/history-reuse-20261213/rpsb-sam50-agree20-online.json)，比同池 SAM33 的 61.2% 低 0.1 pp。保留 SAM33 为同分备选，本轮不再扩档。[冻结配方](evidence/history-reuse-20261213/rpsb-sam50-agree20-plan.json) · [执行回执](evidence/history-reuse-20261213/rpsb-sam50-agree20-receipt.json)。
