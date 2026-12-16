# MCF C 补审｜CMSF、可迁移性与外部权重

**建议：CMSF 不作为第三条独立训练申请，暂不入队。DC-R 仍是这一组的首投，CMGA-R 候补。** [前版送审协议](./PROPOSAL.md) 无实验门、资源或数据改动；本文只增加证据和适用范围说明。

## 1. CMSF 实际机制与消融

在 MCF [固定 rev ed57b2f 三路实现](https://github.com/neulmc/MCF/blob/ed57b2fa43cbf88ff4c1c0c72d34cbb8f62bc505/ultralytics/nn/modules/lmc_multi.py#L247-L294) 及 [双路实现](https://github.com/neulmc/MCF/blob/ed57b2fa43cbf88ff4c1c0c72d34cbb8f62bc505/ultralytics/nn/modules/lmc_multi.py#L411-L452)，每路分两组 3×3／7×7 卷积降至 1 通道，由跨模态共享的 5×5 卷积合并为 (w_m)。另有一条所有模态各自 3×3 压缩后求和的空间图 (g)。每路权重是 \\(\sigma(g+\sum_{n\ne m}w_n)\\)，随后各路特征乘各自的 **单通道空间门**，拼接再 1×1 投回 RGB 宽度。代码的 [Conv 默认有 BN 与 SiLU](https://github.com/neulmc/MCF/blob/ed57b2fa43cbf88ff4c1c0c72d34cbb8f62bc505/ultralytics/nn/modules/conv.py#L39-L78)。不是通道 softmax、没有权重守恒，也没有校准、关系对应或显式可靠性监督；门含本路信息，不能叫纯他路采样。原实现没有保持已训练母体 RGB 完全恒等的旁路，直接插到成熟 ECDet 会改变其输入分布。

[论文表6](https://www.mdpi.com/2079-9292/15/18/4316) 与 [作者十档表](https://github.com/neulmc/MCF/blob/ed57b2fa43cbf88ff4c1c0c72d34cbb8f62bc505/README.md#L109-L124)：CMSF 单加相对三路固定基线 mAP **+.69 pp**（38.38 vs 37.69）、AP50 +.25、AP75 −.78、AP90 −1.06、AP95 **+1.04**；参数 +.14M。对 DC+CMGA 再加入 CMSF，mAP +.18（39.01 vs 38.83），AP50 −1.21，AP75 −.41，AP90 +1.15，AP95 +.42。它随底座改变有不同响应；单加 AP95 值是该表最高，但不能据此事后把 AP95 升为决策量。没有独立同容量单尺度、离配准、替代模态或遮挡实验，不能区分门控本身、规模、跨模态信号及统计波动。

## 2. 为什么暂不独立迁移

- [历史 M2](https://github.com/luqie0106/multimodal-object-detection/blob/f6289452a72cd1396afdca45afb356f7be72dc63/docs/MMD_R19_multimodal_research.md#L69-L94) 已把同位置 RGB 与 IR 特征拼接、用 3×3 sigmoid 门控 IR 残差；[RPSB](https://github.com/luqie0106/multimodal-object-detection/blob/f6289452a72cd1396afdca45afb356f7be72dc63/research/rpsb/model.py#L148-L201) 已有空间门、有效域与有限采样。移植 CMSF 并非代码同构：它是半宽多层辅助干、多尺度权重、双向互门、拼接重投影；但在不重训成熟主路的约束下，只移植单向零起点 IR 补偿门，所得统计问题基本回到 M2/RPSB。不给“换 3/7 卷积大小”独立抢算力。CF-MRC 旧 STOP、J 旧 STOP 不泛化为所有空间门无效。
- 要值得再议，先给实际证据：合法 A700/B700 现有记录中出现可观且稳定的、**能在推理时观测的局部多尺度模态互补**，而不是只在 GT 或最好子群里看到；建立未见场景评价，不以历史 B700 自适应重用作独立确认。若如此，最小候选是固定在 CF-MRC REAL-A/A700 冻结母体的 IR→RGB 小型空间门，保持原生分支并以唯一零初始化投影实现恒等。先验候选对照应含真 IR 跨模态多尺度门、同预算单一尺度或同模态门、同结构无新 IR 内容的 RGB 替身；需要根据新证据事前锁定问题，不在现阶段挑拣对照或扫 3/7/5。即使学习门高响应，也必须同一 B700 固定三族池正式 mAP 兑现，分档 AP 和损伤作风险，不叠加 DC/CMGA、不改评分和源票。
- 如果将来提交 3×700 步方案，最近同设备的 [REAL-A .595s/步、.104s/导出图次、reserved 2.50 GiB](https://github.com/luqie0106/multimodal-object-detection/blob/4af3308a2530ac643a67578f2e392af91394745f/research/r26_a_cfmrc/evidence/terminal/realA-done.json) 给出约 **24.5 GPU分**（2,100步、2,100图次），含20%余量约29.4，单层方案保守申请约 **36 GPU分、45 CPU核分、55分墙钟、7 GiB 主存、4.8 GiB reserved、1.5 GiB 新盘**；不是实际准入。完整三臂 A700 3×17,500 步加余量约 629 GPU 分，含工程及导出保护约 660 GPU 分/720 墙钟，不能塞进今晚既定窗口。重训作者三路网在此成本之外，不能拿论文桌面 GPU 单图推理峰值当训练显存。

## 3. 外部权重：赛制、发布权利、域身份三件事分开

| 范围 | 核实结果 | 判定 |
|---|---|---|
| **AIC2026 外赛／论文语境** | [该外赛公开赛题页](https://www.aicomp.cn/tracks/3633.html) 的赛题二细则列 2,000 组三模态有标签训练资料和另置盲测，允许 ImageNet/COCO/Objects365 等公开预训练权重。论文从有标签 2,000 做作者随机 1,500/500。 | 仅用于理解论文和原权重来源。**不以外赛事条文裁决本课程赛 WBF、资格、许可或提交。** 不能把论文的随机测试名与项目盲测混称。 |
| **本课程赛** | 按负责人所给本场公开权重口径。本次没有通过鉴定的外权重准备使用，也不把外赛的明文禁止或示例列表照搬进课程赛。 | 需要查公开权重的实际许可证、逐件资产来源与训练域；若拟投入，再用本课程赛自己的章程或负责人证据核对。 |
| **作者代码** | [固定仓库 LICENSE](https://github.com/neulmc/MCF/blob/ed57b2fa43cbf88ff4c1c0c72d34cbb8f62bc505/LICENSE) 为 AGPL v3，论文开放许可不替代代码、权重、数据授权。 | 不复制代码到项目；本轮只引机制与公式。 |
| **作者发布的权重** | [README](https://github.com/neulmc/MCF/blob/ed57b2fa43cbf88ff4c1c0c72d34cbb8f62bc505/README.md#L95-L103) 明确列的是 **M3FD** 权重及 split，通过外链提供；[GitHub Releases](https://github.com/neulmc/MCF/releases) 无发布条目。未核实公开 AIC2026 checkpoint 的可验 SHA、训练清单和权重许可，未下载任何 checkpoint。 | M3FD 是作者六类双模态训练，不能直接假定等于课程 12 类或允许当教师。AIC 候选也不因资产“属于公开研究”就可用于 B700；若训练见过 B700 任一场景，应排除开发对照。 |

任何外权重在送审前应有固定作者发布页/文件 SHA、架构和类别映射、允许使用及再分发的许可证据、明确训练/验证清单、与课程数据的逐图＋场景训练暴露审计，不能仅凭已知公开论文或相机相同推断。以上均为只读文献和源码审查；未读图、未评分、未调用训练、未下载权重，不改原计划及 DC-R 冻结提案。