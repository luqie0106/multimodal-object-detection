# B1-T Real+HS 单包生产｜准入阻断

**按负责人停机规则结束。没有启动 GPU、没有生成新 results.zip。** 本次阻碍不是 H600 科研门，也不是现有提交包失效，而是冻结特征的三路 Test1000 原生候选均缺失，且本次不允许补跑三族。不改变 H600 的 B1-T 裁决。

## 原包与已冻结模型

- 唯一允许的基线是 Train1400 IRX Real + SAM33 + Agree20 + HS，TX 原包 SHA256 核对为 **4c40c712141d2b979ea98515d959c297d7e3f609cf71314f42cab1250ec5473a**，与 [原提交包归档](https://github.com/luqie0106/multimodal-object-detection/blob/f6289452a72cd1396afdca45afb356f7be72dc63/docs/evidence/r12-irx-20261213/production/README.md) 和 [H3 既有 1,000 图逐 TXT 字节回放](https://github.com/luqie0106/multimodal-object-detection/blob/7788fc0/research/r22_kiro/h3_realhs/evidence/anchor_admission.json) 同一身份。复核原 S0、non-HS ZIP、H3 锁定的前信用状态、冻结五头 SHA256，均与对应回执一致。H3 的回放证据可复用；发现关键资产缺失即停，未在本次重新回放基线，也未声明本次改分或验包通过。
- 目标是 B1-T 的 48/304 列同定义，不是仅提取 F_A 的 256 维 h。主臂 E(Th) 与 Q(T) **都依赖**三个指定 A700 模型的 24 个见证列，每路 8 列，涉及同类候选、固定 0.50/0.75/0.90/0.95 及原生置信度，按真实父框顺序消耗未用见证。

| 固定见证源 | TX 已核对的原始候选范围 | 可用于本次 Test1000 |
|---|---|---|
| F_A A700 ECDet 17,500 步 EMA | R19 A/B，C-3R H600 raw | 未找到同 checkpoint、同候选口径缓存 |
| R_A A700 RF-DETR | R20 A/B/H | 未找到 |
| D_A A700 DEIMv2-X | R20 A/B/H | 未找到 |

已核对 R20 资产清单及出库目录，另在 TX 的研究、生产和任务紧凑回执中按三个精确 checkpoint SHA 搜索。命中仅为已知科研来源及其派生回执，未找到可复用的同身份 Test1000 预测。H3 可用的 Train1400 IRX Real、RF Full、R28 XFinal 异于指定折模型；其中 XFinal 的 Test1000 FDR sidecar 不是 D_A 的原生候选，也不能用 H3 影子投影代替真实强池逐框特征。新抽一次 F_A 的 h 亦不能补齐当前冻结接口。缺失整路证据不同于该图该阈确无见证，不做填零。

## 终止与回执

- 只有低优先级的元数据和锚点摘要核验，没有正式服务、GPU 互斥锁占用、前向、拟合、改分、重选席、提交，也未打开测试图像或标签。正式 CPU/GPU/服务时长为零；TX 可计量的只读出处检查累计 1.25 核秒，个别简短 SHA/目录浏览未单独计时。不再消耗预算。
- [结构化阻塞回执](admission.json)。天选保留原 61.7% ZIP 和全部历史资产；没有新的包、SHA 或改分行数可报告。主仓 main 未修改。不自动启动后续任务。
