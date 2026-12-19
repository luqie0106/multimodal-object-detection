# 给 Kiro：Round 27 用到的 MMD 实证补充

2026-12-19，北京时间。只读已有原始日志、冻结结果与机器回执。此分支**只补证据、不变更正式队列、不取消 B、不设新的双池/AP75 否决线**。未重新推理、训练、评分，不看 Test1000，不转交权重、逐图候选、图像、标签或原日志。可机读的汇总：[统一指标](metrics.json) · [ECDet-X 50 轮训练器曲线](ecdet_train1400_curve.json) · [精度修正的 SAM 全链复用资格](SAM_REPLAY_STATUS.md)。

对照原文：[Kiro R27](https://github.com/LouisLu010/multimodal-object-detection/blob/9d5a68e08282ea3ad36332294c992405b3808900/research/kiro/reports/20261219-round27-external-detector-research.md) · [h2probe](https://github.com/LouisLu010/multimodal-object-detection/tree/9d5a68e08282ea3ad36332294c992405b3808900/research/kiro/h2probe)。该 CPU 探针的 H2-X 是 COCO-only 官方权重、载入 818/831；1024²/b2/FP32 的**一次**随机输入训练步 15.14 s / 8.35 GB RSS，对照 ECDet-X 13.52 s / 7.87 GB。约 5.5 GiB、4.5 小时是外推，不是 5050 实测。本交接也未验证许可或开新 H2-X 实验。

## 1. Swin：真实配方、用时与断点

| | L：Co-DINO Swin-L，固定 E6 | B：Co-Deformable-DETR Swin-B，固定 E10 |
|---|---|---|
| 父本与冻结 | 官方 O365→COCO，Swin-L 整骨干冻结；训练原检测器/新类头，保留 RPN/RoI/ATSS 与 DN | 既有 A-original 官方父本，只解冻 Swin 最后一 stage，训练原检测器/新类头；保留原生辅助分支 |
| 实际剂量和图形 | Train1400 RGB，种子 46，6×700 = 4,200 步，microbatch 1/累积 2，1024² **面积**等比（16:9 内容约 1365×768），交替 HFlip | Train1400 RGB，种子 46，10×700 = 7,000 步，microbatch 1/累积 2，1024² **面积**、原等比处理与采样 |
| 精度/优化 | BF16 AMP、SM120 融合 MSDA、FP32 敏感路径；encoder checkpoint 重算，冻结特征 no_grad；fused AdamW FP32 状态、WD 1e−4、clip .1、无 EMA/无 GradScaler | BF16 AMP、SM120 MSDA、FP32 敏感路径；真实末段 checkpoint 重算；六组 fused AdamW、衰减 .05 或 0、clip .1、无 EMA/无 GradScaler |
| 已生效 LR | 1e−6→1e−5（200 步 warmup），余下 cosine→1e−6。4200 条实际 LR 对源逐项相同；并非尚未降过 LR | 原峰（骨干末段/继承检测器/新头）1e−5/2.5e−5/1e−4，350 步 warmup 后 cosine 到各自 0.10 倍：1e−6/2.5e−6/1e−5。六组实际状态一致，不等于逐步日志全存 |
| 真实资源 | 训练 GPU 锁 11,248.783 s，约 31.2 min/轮；reserved 7.340 GiB；H600 导出实际 255.861 s、reserved 2.600 GiB（完整导出锁 275.656 s） | 训练 GPU 锁 6,005.718 s，约 10.0 min/轮；reserved 3.971 GiB、host 约 8.00 GiB、swap 0；旧末 16 步中位 .84874 s/步 |
| 原生 E05 H600 | **31.62881%**，AP50/75/90/95 52.69223 / 31.25029 / 10.86345 / 3.05439 | **47.86712%**，AP50/75/90/95 74.88257 / 48.69935 / 19.76395 / 7.24635 |

实际源：[L E6 配置及入口](https://github.com/luqie0106/multimodal-object-detection/blob/d71d35ccc2566ce99ccbbb99c60767f54e99e549/research/codino_swinl_tx_20261217/formal_transfer/README.md) · [L E6 结果](https://github.com/luqie0106/multimodal-object-detection/blob/d71d35ccc2566ce99ccbbb99c60767f54e99e549/research/codino_swinl_tx_20261217/formal_transfer/E6_RESULT.md) · [B E10 冻结修订](https://github.com/luqie0106/multimodal-object-detection/blob/74ff1e9f9a5643a1f26ad63d0e1bf8c2157a02e5/research/codetr_swinb_route_b/B10_DUAL_QUEUE.md) · [两者 LR/真实资源复核](https://github.com/luqie0106/multimodal-object-detection/blob/4f1ce98484e0ec9522aad9df692d7859301171f6/research/swin_lr_audit/20261218.md)。B 与 L 虽同属 Co-DETR 工程，但 query 头和骨干冻结范围不同，并非两个同配置种子。

- **L 可用端点**：E6 推理 `endpoint.ckpt` SHA `6df1872d992d8e647f1d124ba408d2cdd7c09d65110f301afbbc673c39364482`；原 E6 真恢复文件 `7dc2828e49b02b8b8f5b84956855b2d6fa438336fb0aee130a0dfd3054986b09`，两者不混用。原 6 轮 loss 中位 93.858→55.083→46.024→41.493→40.148→39.205，无每轮独立 AP。后来[真 E7 验读停点](https://github.com/luqie0106/multimodal-object-detection/blob/fdacaf83414f8e075e8b73cb93897ff421d4a85f/research/fifo_error_isolation/l_decoupled/evidence/e7-actual-independent-readback.json)为 4,900 步，356 个 AdamW 状态，下一轮 E8，GPU 锁实际 1,913.507 s；不写成 E8 已训练或 E7 有新 H600 AP。旧 E6→E24 调度从 1e−6 再热到 5e−6（200 步）再降到 1e−6，与官方 16e 的阶梯不同；后续只用实际冻结的续训包与负责人指定目标。
- **B 可用端点**：`final-native.pth` SHA `8d6cbb8eecae731b3bd973aaf48d8919d8bc5a0ecdfb3900bc982f9bbc251ebc`；`final-resume.pth` SHA `e9d4e5d0e67c7fa5710a42e438696abe5dbf9229d83270cfc5f4c6ddeafb89d5`；386 个 AdamW 状态/六组，下一轮 E11、全局索引 7000。旧尝试虽打到 14,000 步，终点保存失败，**无可用 E20 端点**。本次只读时原 #175 尚 queued，任意轮停止 `-v2` 通过真实系统 CPU 父入口但未登记、未跑 GPU，不得并行重复。此段按绝对索引保持原组倍率，从 0.10 线性回暖到 0.50（700 步间隔）再 cosine 到 E50 的 0.10；当前拟定执行只至 E20、不自动到 E50。[保护/停点实现与实测边界](https://github.com/luqie0106/multimodal-object-detection/blob/3d25b64068dc5120a0a92c26f3aa749cea8d2bdb/research/codetr_swinb_route_b/b50_continuation/B_OWNER_EPOCH_HOLD.md)。

## 2. Kiro §3.4：双池条件边际已有，不用再做

H600 E05，真实 IRX 的旧 S0 代理，均保留 C3。相同图、同一前后端；L/B 各作为单一路加权 ×2，原精度/原候选。同 600 图、364 场景，不是两个独立数据集。与生产 Full+SAM33+Agree20+HS 有差异。

| 池 | REF | L | B | LB | B 已有 L 时：LB−L | L 已有 B 时：LB−B |
|---|---:|---:|---:|---:|---:|---:|
| P2E2 | 60.37647 | 60.50502 | 60.44804 | 60.53413 | +0.02911 pp | +0.08609 pp |
| P13E2 | 60.46408 | 60.51336 | 60.44841 | 60.52374 | +0.01037 pp | +0.07533 pp |

原 [冻结四臂结果和区间](https://github.com/luqie0106/multimodal-object-detection/blob/d71d35ccc2566ce99ccbbb99c60767f54e99e549/research/codino_swinl_tx_20261217/formal_transfer/LB_E6_E10_RESULT.md)。L 是两池更强的单臂；LB−max 配对区间 −0.191～+0.138 / −0.193～+0.124 pp，不能解释成有效协同。B 点值恰在 Kiro 建议的 +0.03 pp 附近/以下，但这是**旧 E10、旧解码、固定旧 S0**，不是取消已批准 B 续训的证据，也不代表 B 新端点可兑现。用户已手工报告过旧 L+B 包 **61.8%**；线上与这些 AP 分开。

## 3. Astra：B E10 FP32 和多头，真实同一遍 H600

既有机器凭据：`runs/research/astra-detector-cpu-20261219a/`，Mac 汇总原 `research-handoff/astra-detector-20261219/{REPORT.md,RUN.md,evidence}`；原报告/统计 SHA 清单与摘要在 [metrics.json](metrics.json)。真实 RTX 5050 GPU 服务 **159.364 s**、600/600、退出0、无优化更新，进程内 156.922 s，reserved 1.20 GiB、host 4.3 GiB、7,200 次融合前向调度。同一次骨干/编码器输入，原生 Q 逐图与旧封存一致。

| 原/同遍读出 | mAP50–95 % | AP50 % | AP75 % | AP90 % | AP95 % |
|---|---:|---:|---:|---:|---:|
| BF16 原 Q | 47.8671 | 74.88 | 48.70 | 19.76 | 7.25 |
| 只把相加后 sigmoid 转 FP32 | 48.7512 | 75.02 | 50.29 | 20.55 | 7.72 |
| Q32：相加前转 FP32、后续框计算保持 | 48.7443 | 74.26 | 51.04 | 20.26 | 7.75 |
| 再将末层回归 MLP 转 FP32 | 48.7443 | 74.26 | 51.04 | 20.26 | 7.75 |
| ATSS 原生 | 48.2254 | 73.07 | 50.80 | 20.04 | 6.08 |
| RPN → RoI 原生 | 48.0498 | 75.52 | 49.79 | 16.09 | 4.39 |

Q32−Q 为 **+0.87721 pp**，名义场景配对区间 [+0.60892,+1.12944]。固定类别、分数、同查询和顺序；B 的 FP32 参考框被 BF16 原地相加路径重新量化，解码前升精度修了坐标，不是重训。相同 B 槽位的固定池读数：

| 池 | 原 LB | 只用 Q32 | Q32/ATSS/RoI 三头等分旧 B ×2 |
|---|---:|---:|---:|
| P2E2 | 60.53413 | 60.53186 | 60.48724 |
| P13E2 | 60.52374 | 60.54835 | 60.57163 |

没有稳定双池净增益；三头在这里各 ×2/3，**不是**保留原两票另追加的方案，不能代替后者的实际评价。无需为上述数据重跑 B。36,032 个原 Top100 对应查询的六层定位中位步幅为 3.100/2.477/1.156/0.0117/0.0055/0.0012 px；3 图的 900 个固定 E10 隐藏态在官方及 E10 回归 MLP 中出现相同的后三层第二 ReLU 近零行为。这不证明所有真实样本或训练梯度都失活。共享三头的 GT 并集也不是净 AP。单臂、解码与独立的新残差训练，是三个不同假设。

**真正独立的多头加票（六臂已出分）**：[固定报告 e5bbb15](https://github.com/luqie0106/multimodal-object-detection/blob/e5bbb15d58aa035a2a3e0076d0e99d74dfa30684/research/codetr_swinb_route_b/aux_add2_review/README.md)。保留 L×2+Q32×2 原票，另加 ATSS×2、RoI×2、两头各×2，对应 P2/P13 增量 −0.06469/+0.02293、−0.19288/−0.11867、−0.14303/−0.12867 pp；各名义配对区间均跨零。实际 CPU 515.425 核秒、517.747 墙秒、2.22 GiB、零 swap/GPU，退出0。与上表拆分旧 B 票的三头方案不同，另加票也未见可主张的池收益，不自动生产。

**独立 B 后三层审查（准备，不是新结果）**：[固定报告 08bc54b](https://github.com/luqie0106/multimodal-object-detection/blob/08bc54b0641c1ee2c0b3fcb347b074c684e1cbec/research/b_last_residual/README.md)。第5层三矩阵相对变化 0.47811/0.47817/0.47806%，与 7,000 步轨迹纯 WD 的 0.478291% 相容；标量范数不证明方向或实际训练零梯度，第4/6层也不符合纯 WD。真实 MLP 在合成输入可激活；零门夹具只证梯度边界。Q32/零起点 RES/克隆 MLP 已做 CPU 小样，旁路短训未获准、未执行，天选实际调度/导出与 E05 评分尚未完成全链接入。

**L 提醒**：CPU 真图 8 张/45 GT，原生 Soft-NMS 类偏移使 395/2,400 框退化；原生 21.73%，只升偏移精度 21.31%，完整 FP32 坐标链 24.53%。小样本、非完整 H600；另获批的五臂只待真实正式收据，不预报结果，更不能套用 B 的最终参考框捷径。

## 4. ECDet-X 与 IRX：实测不是外推

**ECDet-X RGB Train1400**：官方预训练非头、batch2、1024²、BF16；50 轮、35,000 次 optimizer/EMA 调用（1 次零 LR），不回载 Best。GPU 积累训练 13,886.96 s，训练器原生逐轮评价另 6,645.79 s；单轮训练中位 277.88 s，峰 reserved 5,440,012,288 B。训练器 COCO AP（不是 E05）E5/E10/E20/E30/E40/E50 为 42.14185/46.95472/48.94607/53.25572/56.64583/57.31581%。独立 E05 NMS70 Top100 的 **Final50 是 56.65180%（AP50/75/90/95 82.83765/58.97904/26.25454/10.87498）**。E10 没有相同 E05 的已有值，不能把 46.95472 放进跨模型 E05 晋级门；不能把 IRX 耗时或 Train2000 混充这条曲线。[ECDet 官方 closeout](https://github.com/luqie0106/multimodal-object-detection/blob/80f6e1ea509064a8b59b19af645900d400947b70/docs/MMD_ECDet_X_closeout_20261210.md)。

**IRX 同一 Train1400 Final50 EMA，真实 IR vs 固定 Zero IR**（H600 E05、NMS70/conf .001/Top100；不是 Train2000 或跨不同模型）：

|类别|Real AP50–95 %|Zero AP50–95 %|Real−Zero pp|
|---|---:|---:|---:|
|person|54.43737|54.53286|−0.09550|
|boat|60.33520|60.12673|+0.20847|
|animal|58.38350|58.48570|−0.10221|
|seat|77.68181|77.73889|−0.05708|
|sign|45.27463|45.07611|+0.19852|
|bicycle|48.07045|48.22218|−0.15174|
|car|53.70863|53.44720|**+0.26144**|
|ball|36.77151|37.71236|−0.94085|
|light|50.16001|50.34314|**−0.18314**|
|garbage can|56.92501|58.21449|−1.28948|
|uav|55.23770|55.88114|−0.64344|
|tricycle|88.20368|88.20368|0.00000|
|宏平均|57.09912|57.33204|−0.23292|

来自 [Round 15 已封存逐类收据](https://github.com/luqie0106/multimodal-object-detection/blob/f5e8e66d08cc12ad40660db9e3c38161c6516e69/docs/evidence/kiro-round15-u1-20261214/kiro-requested-readouts.json)。R27 所写其他对照“light +6.7 至 +9.8”不能代替本次同权重实测。本测试没有建立 light/car 的强 IR 内容增量，也不排除不同的候选级、配准或监督方式。

**别把旧 H2‑M 当 H2‑X。** 已有实际 H2‑M 是 VisDrone M 官方父本，RTX 5050 1024/b2/BF16，实际 23,842 更新（34.06 轮）、reserved 峰 3.17 GiB，H600 单模 41.25182%；固定 C3 替换为 −0.37978/−0.29123 pp，后续同历史池保留 C3 的 ×2 追加为 −0.16562/−0.08316 pp。后者真实评分来源 `runs/research/astra-h2detr-h600-add2-20261218a-resume/metrics.json`（SHA `b98d04192947c0b62e28dee344f175faed79e11fb7809507886cc8297bb7ce9a`）。这是 X 上的迁移与互补性风险提示，不成 X 否决门；R27 的 X 表仍只外部/CPU。另有 [H2-X 本地候选工程准备 853d7048](https://github.com/luqie0106/multimodal-object-detection/blob/853d7048c1c0b18c70e7f9c56118460560803093/research/h2detr_x/README.md)，已核真实公开权重与本地清单，但还不是真实 MMD GPU 训练或评分。

## 5. 下一次如何更新

等**实际受控终态**再追加一行：模型尺度与初始化；Train1400/2000；轮次和有效更新；checkpoint SHA 与退出状态；原生还是 FP32、每个辅助头及共享前向身份；H600 单模及同一 REF 的双池增量；实际 GPU/CPU/内存；单独标注线上反馈。若只有资格、计划、负面点值或被保护暂停，照录对应状态，不能写成已完成或拿旧结果替代。保留原 B/L 计划及所有历史包。此交接不准自动训练、生产、扫参或暂停。
