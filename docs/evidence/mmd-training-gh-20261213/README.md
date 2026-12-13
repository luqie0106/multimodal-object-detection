# G/H 训练侧科研准备｜2026-12-13

入口：主仓 `f9d0fd92e87c809c874590cb944430f48d186def` 的 AGENTS.md。G 与 H 分别由独立 GPT-6.3 Astra XHigh 原生子代理执行，主控核查源码与证据。未启动 Work/Codex、GPU 或训练；未访问 Test1000、未改生产资产、未干预 Kiro Round 12。

## G｜原生定位损失与评价目标：结案

- [DEIMv2 C3/RGB60 固定源码](https://github.com/Intellindust-AI-Lab/DEIMv2/blob/f005f50ce565e63f6c298feccb51901a98c3d035/engine/deim/deim_criterion.py#L111-L213)：MAL matched 正类 BCE 目标 stopgrad(IoU^1.5)；回归使用 5×L1 + 2×(1−GIoU)；FGL 为按 stopgrad(IoU) 加权的相邻 bin 四边分布监督，配置权重 .15；DDF 是同模型末层对辅助层的定位分布蒸馏，配置权重 1.5（不是新增 GT）。[matcher](https://github.com/Intellindust-AI-Lab/DEIMv2/blob/f005f50ce565e63f6c298feccb51901a98c3d035/engine/deim/matcher.py#L93-L121) 的普通代价由分类、L1、GIoU 组成，后期才换用 −p·IoU^4；[有效配置](../r32_astra/r28/train/effective_config.yml#L337-L365) 与 [续训入口](https://github.com/luqie0106/multimodal-object-detection/blob/8365607/research/heterogeneous_kd/native_admission.py#L316-L324) 支持实际使用此路径。
- [C4 DEIM 固定源码](https://github.com/Intellindust-AI-Lab/DEIM/blob/09d35d53d39ee3145a1e61e3a989b28b9468d1dd/engine/deim/deim_criterion.py#L111-L213) 与 [ECDet 固定源码](https://github.com/Intellindust-AI-Lab/EdgeCrafter/blob/d8752b75c9beaecfcdd0e5cd207bae3b6946ae23/ecdetseg/engine/edgecrafter/criterion.py#L111-L160) 也有 MAL/L1/GIoU/FGL/DDF，不能套用 C3 的后期 matcher；它们使用 focal/L1/GIoU 代价。有独立分类质量目标的还有 RF（IA-BCE：stopgrad(max(.01,p^.25·IoU^.75))，见 [有效配置](../full-production-20261213/rf-effective.json#L81-L87)）和 [LT-DETR@0d0ec65](https://github.com/lightly-ai/lightly-train/blob/0d0ec65bea3ef952ae51f93440d9986333dc5b79/src/lightly_train/_task_models/object_detection_components/rtdetrv2_criterion.py#L96-L161)（VFL，正类目标与权重皆含 IoU）；两个后者均保留 L1/GIoU 回归。
- CPU 梯度反例（非真实模型梯度）：等宽、同高框仅水平平移 d>0，宽 w=.1 时 GIoU=IoU=q=(w−d)/(w+d)。|∂(5L1+2(1−GIoU))/∂d|=5+(1+q)^2/w。q=.50/.75/.90/.95 对应 27.500/35.625/41.100/43.025；中心有限差分 h=1e−6 检验一致。小 loss 不意味着小梯度。公开 [α-IoU](https://proceedings.neurips.cc/paper_files/paper/2021/hash/a8f15eda80c50adb0e71943adc8015cf-Abstract.html) 的 1−q^α 与直接 q^α·(1−q) 不是一回事，未 detach 的后者可能在低 IoU 反向。论文结果不可外推成本项目 AP。
- 唯一尚未实证的窄问题：[DEIMv2 loss 路由](https://github.com/Intellindust-AI-Lab/DEIMv2/blob/f005f50ce565e63f6c298feccb51901a98c3d035/engine/deim/deim_criterion.py#L229-L318) 分类使用逐层 Hungarian、几何可用跨层合并集合；只在后者的 query 可能同时收到定位正监督和分类负监督，也可能只是合理去重。未来若恰有 Train1400 训练态张量，可检查同 GT 去重后独占 .90/.95 命中，以及进入 LQE 之前的四边张量上分类与几何梯度点积。现有 [512 图教师匹配探针](../../MMD_teacher_matching_opportunity_20261210.md) 只保留末层，不能辨识该问题；历史 YOLO 分类质量实验不是现代亲本回归重加权的等价实测。
- **裁决：关闭泛化高 IoU 加权与重开 matcher，不批 GPU。** 没有证据证明普遍梯度不足；也不能说任意回归重加权已被实验证伪。[KD-e10 普通臂](../mmd-next-stage-20261213/kd-e10-result/README.md)相对不续训 RGB60 单模 −1.74551 pp，两池分别 −.12429/−.04574 pp。若将来有新证据，只改变一项训练变量，匹配训练条件；H600 单模和 V36-dual22-addRGB2 ±ECDet2 固定同槽，另比不续训母体。双臂各 700 步与两次导出的名义 GPU 约 17.3 分钟（未含开销），另 CPU 打分约 16 分钟；未执行。

## H｜区域 Depth 内容：真实 CPU 证伪，关闭当前机制

### 设计与证据

- [RPSB 实际训练入口](https://github.com/luqie0106/multimodal-object-detection/blob/0e16be8/research/rpsb_train.py#L204-L260)是 RGB 主干、独立 IR patch embedding 和共享冻结 DINOv3，不含 Depth。固定真实有效掩码时，历史 [RPSB real/zero/shuffle](../heterogeneous_kd_20261209/source_receipts/rpsb/score.json#L387-L459) 的 H600 mAP 均约 55.9385%，不证明真实 IR 内容贡献。
- [旧 7 通道加载](../../../ultralytics/data/multimodal.py#L9-L57)直接拼接并将 uint16 右移 8 位，既不验证配准，也不等同于本次设计。ZED 双目深度来源不保证逐像素配准或绝对物理单位。[R36 原始回执](../r36/an2-b1.json#L268-L397)中，大且中心有效的目标上 raw−roll AUC 优势从 IoU .50–.70 的 +.06910 缩到 .85–.95 的 +.00408（分带样本不同）；旧 roll 同时移动有效掩码，不能隔离深度内容。R36 三臂学习版在可见记录中是[提案](../../MMD_R36_claude_research.md#L91-L105)，不是训练结论。[CMX](https://arxiv.org/abs/2203.04838)、[SA-Gate](https://www.ecva.net/papers/eccv_2020/papers_ECCV/html/1399_ECCV_2020_paper.php)仅提供选择性融合机制参考，非本任务的 AP 或可靠性监督证据。
- 只读复用纠偏 P1 的 1.0×、384+384 维 RGB/IR ROI 缓存和原五折。核对 70/70 分片 SHA，1,400/1,400 标签 SHA，18,030 ROI 身份（10,389 正／7,641 背景、608 场景，五折无场景跨界）。没有重新提特征。A=RGB/IR+16 格原位有效率+16 个零槽；B=以 16 格真实相对 log-depth 替换零槽；C=同一 ROI 内仅置换有效格的深度内容、掩码不动。容量、ROI、目标、折与固定线性读出不变，标准化只在各自训练折拟合。1,300 张 uint16 PNG、100 张 8 位 JPEG；650 个 JPEG ROI 与 3,988 个支持格式但全空的 ROI 均保留、不提供深度内容。13,099 个 ROI 的真实与置乱深度向量不同。
- [冻结协议](protocol.json)事前规定：主集 B−A 与 B−C 均需 AUC ≥+.005 且各 ≥4/5 折同向；大且有效子集只描述，不挽救主裁决。

| 比较口径 | A | B | C | B−A（正向折） | B−C（正向折） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 全体 18,030 ROI | .972442 | .973923 | .973855 | +.001481（4/5） | +.000068（3/5） |
| 大且中心有效 6,133 ROI | .963863 | .966921 | .966582 | +.003058（4/5） | +.000339（3/5） |

15/15 拟合收敛；/usr/bin/time 墙钟 62.07 秒，CPU 56.40 秒，进程峰值 RSS 614,124 KiB，退出码 0，单线程、GPU 0。Alpha、随机种子和退出约束均见协议。完整折级 AUC、分母、收敛诊断和源码 SHA 见 [report.json](report.json)；天选 `runs/research/h-depth-p1-20261213-bhkwar/` 保留 `probe.py`、`protocol.json`、`runtime.txt` 以及原始 OOF，仅上传紧凑证据。

**裁决：关闭当前 4×4 相对深度条件残差立项，不交付训练配方、不占卡。** A→B 有很小变化，几乎全部也能在 C 获得；这不支持空间排列对当前读出的独立增量，也不能把 C−A 直接归因于某个物理机制。原 P1 是已有标注 ROI/匹配背景的对象性读出，基线高，不是实际检测 AP 或严格定位检验；结果不否定其它深度编码、非线性检测器或可靠配准下的深度价值。无需用当前结果调整门槛或追加变体。
