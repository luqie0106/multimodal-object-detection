# 固定窗 K × 成熟 RGB ECDet1400｜单包生产完成与双机验收

**天选真实退出 0，Mac 已拉回并独立验包，未提交。** 这是已授权的原 61.7% 生产锚点旁路实验，不是线上成绩，也不把已锁定的成熟 H600 增益视为新父流在线的净收益。

- 唯一交付：`~/Documents/mmd/runs/production/k-ecdet1400-realhs-20261216a-receipt-resume/delivery/results.zip`；天选保留独立原件。
- SHA256 **`b37f2b7684e6fe6fd86f90c3e4b188138c72bfbcb47f149920f9c25ad4d6834f`**，2,498,492 字节。天选与 Mac 独立 SHA/CRC 一致；1000 图名集合逐一等于原 61.7 锚点；100,000 个框，12 类合法，单图不超过 100 条。
- 原 61.7% 包 `4c40c712141d2b979ea98515d959c297d7e3f609cf71314f42cab1250ec5473a` 保持原样。只替换零基索引 25：Train1400 IRX Real ×2 → Train1400 RGB ECDet-X + K ×2。残余成员、权重总量 46.5、C4/Best79 原生旁路与原评分链未改。这是**换 RGB 母体加 K**的组合读数，不是隔离 K 单机制。
- [冻结提案](K_PRODUCTION_PROPOSAL.md)，执行恢复实现 `080aef456c9345d7cab7415a72dd64e00d2b392d`；[首轮路径错误](K_PRODUCTION_FIRST_STOP.md)完整保留。唯一续跑将允许范围限定为冻结清单里的 `visible/<basename>`，保持真实路径容纳、逐图大小/SHA 与指纹校验。复核双锚点和实现身份，复用已严格通过的 1000 图 S0 旧回执，无重复旧 WBF。

## 正式链路与变化

| 项 | 实际 |
|---|---:|
| 1000 图冻结路由、裁片／额外整图 | 926 次／0 次 |
| 裁片 post 准入与显存 | FP32 误差 0；reserved 450 MiB |
| 局部进入槽内 NMS 前／保留 | 202,612／142,410 |
| 原签名 26 路完整重融合后的 S0 | 1000 图／99,976 框 |
| SAM 逐图编码／新增唯一提示 | 1000 图／53,551 |
| SAM 真新行／与原锚点精确提示同行复用 | 53,559／46,417（约 46.43% 复用） |
| HS 入选／原 primary 被置换 | 5,432／5,408 |
| 新旧最终图有变化／类和坐标完全相同行／六字段完全相同行 | 1000／48,796／43,248 |

SAM 只复用同图、同冻结模型和真正提示完全相同的项；重复使用同图同新提示的 8 行不增加新的唯一计算。生产链仍保留 RealCredit、TransferExpanded、NMS90、Top100、SAM33、Agree20 和 HS，未另加来源、变体或训练。

## 资源与定位

- 含首轮失败和只读诊断保守记账：CPU **981.014 核秒**（16.35核分钟），服务墙钟 **994.808 秒**（16分35秒）；GPU 持锁 **383.865 秒**（6分24秒，裁片 86.756 / SAM 297.110 秒）。
- RAM 峰 7.701 GiB，SAM CUDA reserved 峰 3.639 GiB，新增盘约31.95 MiB，swap 0；均在冻结资源内。
- [天选真实退出及总资源](evidence-k-production/complete.json) · [systemd回执](evidence-k-production/service.json) · [FIFO](evidence-k-production/queue.json) · [续跑锚点](evidence-k-production/inherited_anchor.json) · [首批裁片](evidence-k-production/crop_admission.json) · [SAM 统计](evidence-k-production/sam.json) · [天选验包](evidence-k-production/package.json) · [Mac 独立验包](evidence-k-production/mac-package-verification.json)。
- Git 只保留实现及结构化回执，逐图预测、裁片中间物、SAM实证和提交 ZIP 留授权设备，不推仓。没有线上结果、没有提交、未释放 Dense/RF hold、未改 main。
