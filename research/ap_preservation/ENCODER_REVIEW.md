# ECDet-X：密集辅助监督与跨层归属冲突独立评审

北京 2026-12-16。仅审查公开源码、固定协议与既有归档；未接入训练机、运行数值实验、读取 H600/Test1000 资产或排队。依据 [main/f628945](https://github.com/luqie0106/multimodal-object-detection/blob/f6289452a72cd1396afdca45afb356f7be72dc63/AGENTS.md)。不修改 [67e6ee7 §A/B](https://github.com/luqie0106/multimodal-object-detection/blob/67e6ee7e9d257b2183d804414cc1263b84d02a82/research/ap_preservation/PROTOCOL.md#L95-L116)。

**裁决：§A 按已批方案独立执行；§B 作为不依赖 RF 的第一训练备选，但现在不投 165 GPU 分钟。** 先确认旧对照可用、目标有实质覆盖。另有一个更便宜的训练缺陷线索，尚无本项目效应证据，不排在 §B 前面，不捆绑两项。任何新算力均需单独审批，经既有 FIFO 串行、已批生产优先。12/22 北京时间前若不够留出权重转换、验包及回退窗口，放弃新训；不压缩原训练时钟。

## 1. §B 增加的是空间监督，不是新标签

[实际配置](../../docs/evidence/c3r-20261214/cfg/ecdet/ecdet.yml#L15-L82)与 [X 覆盖配置](../../docs/evidence/c3r-20261214/cfg/ecdet/ecdet_x_tx_1024_mmd.yml#L57-L102)相符：[HybridEncoder](https://github.com/Intellindust-AI-Lab/EdgeCrafter/blob/d8752b75c9beaecfcdd0e5cd207bae3b6946ae23/ecdetseg/engine/edgecrafter/hybrid_encoder.py#L433-L455) 给出三张 256 通道图，步长 8/16/32。[原生查询](https://github.com/Intellindust-AI-Lab/EdgeCrafter/blob/d8752b75c9beaecfcdd0e5cd207bae3b6946ae23/ecdetseg/engine/edgecrafter/decoder.py#L659-L687)先选 300 个位置，后算对应初始框；新支路可把前景/四边目标直接给未入选位置。主路已有空间特征反传、跨层回归并集、DN/FGL/DDF，不是原来只有一个监督点。也不等同于在池内择框、换种子或提高高 IoU 权重。

[RT-DETRv3 表4](https://arxiv.org/pdf/2409.08475#page=8) 的 COCO R18 一对多 CNN 辅助臂 46.5→47.4，有投入路径先例，不是本项目结果。这里用类别无关的点到边辅助头，不复现该模型。[旧 R37](../../docs/MMD_R37_novel_research.md)暂缓 Co-DETR 的理由是整套模型与训练栈，并未实证否定这条支路。[K1-a2](https://github.com/luqie0106/multimodal-object-detection/blob/0ecce69aa406fd46f9c8831a08e1f2bd1d3be0e9/research/r24_b/RESULT.md)中 F 的 B700 FULL/GEO/RECALL 为 +2.023/+.354/+.326 pp，说明值得检验 F 的作用，不是新支路的预计增量。各数不可相加。

### 只解决实际阻断

1. **旧对照。** [F_A](../../docs/evidence/c3r-20261214/README.md) 从[官方 be9c77cd…](../../docs/MMD_ECDet_X_migration_admission_20261209.md)重新训练，17,500 次调用，EMA 4d6a2478…。[训练配置第 18/45 行](../../docs/evidence/c3r-20261214/cfg/ecdet/ecdet_x_tx_1024_mmd.yml#L17-L45)指向 A.json 与旧 val.json；[通用入口](../../docs/MMD_ECDet_X_formal_entry_fix_20261209.md)还会逐轮验证。不能据此断言 F_A 用了留出集，但新入口须在构造 loader 前封闭旧 val/自动导出，禁止靠关闭末轮导出替代隔离。当前连接未解析到短 SHA 3e8489a 的 prepare.py/fa.sh；实际部署前核对原训练源、真实训练种子、主路初始化、loader 顺序、增强与时钟，不用划分 seed 猜。若不匹配即停，不自动加训对照。
2. **最便宜的否决。** 另批后，先只用 A700 既有标注做静态支路赋值，按 1024² 原生 resize、原面积破冲突规则；记录覆盖 GT 比例、每 GT 有效正点数、重叠抢占、零正点及分层。固定 21,504 点/图；小于步长的窄框可能没有正点，不能以总正点数掩盖。建议事前止损：5,093 GT 中有正点 <90% 或至少两点 <70% 则暂缓，不改分层；这些是新增投资筛查建议，不是原 §B 科学门。静态不等于增强后覆盖，正式 20 步仍记录后者。不需读图、不需前向，规划上限 CPU 2 核分、墙 3 分、RAM 1 GiB、新盘 0.02 GiB、GPU 0；单核低优先无 swap，未测速。
3. **监督实现。** 按增强后实际有效 GT 生成点距，清理失效框；先对整批累加再除正点总数，GIoU 必须逐正点成对计算，不建所有点×点矩阵。辅助头在主路加载后独立 RNG 构造，norm/偏置无衰减，EMA 明确剥离，原生严格加载。应记录联合裁剪前的辅助/原目标梯度范数、编码器是否收到有限非零增量及原路实际更新。新增 focal 和 GIoU 会同时影响前景表示、定位以及全局 clip=.1 的更新比例，不能仅靠一个训练对照归因为纯定位增益。首 20 步算入正式训练，超限即停。
4. **投入回报。** [历史训练](../../docs/evidence/c3r-20261214/fa.time) 7,217 秒，×1.1×1.2≈159 GPU 分，160 训练 + 5 导出可信但未实测；CPU 300 核分、服务 205 分、RAM 10 / reserved 6.6 / 新盘 8 GiB、工程 6–9 h。生产另批 330+18 GPU 分/660 核分/410 墙分/12、6.6、12 GiB，变为 Train1400 RGB 替 IRX Real ×2、分母 46.5，输入角色改变；弱三族增量不能保证 61.7% 成熟池改善。若需新母对照优先放弃，而不是再花 155 GPU 分。核准权重资格与生产合规前不建议转换。

## 2. 独立次选：同一查询究竟该回归哪个实例？

[末层 MAL](https://github.com/Intellindust-AI-Lab/EdgeCrafter/blob/d8752b75c9beaecfcdd0e5cd207bae3b6946ae23/ecdetseg/engine/edgecrafter/criterion.py#L111-L159)使用最终 Hungarian 指派 h(q)，质量是对该 GT 的脱梯度 IoU；[GO 并集](https://github.com/Intellindust-AI-Lab/EdgeCrafter/blob/d8752b75c9beaecfcdd0e5cd207bae3b6946ae23/ecdetseg/engine/edgecrafter/criterion.py#L287-L377)在 use_uni_set=True 时取末层、辅助层、pre、encoder 同一 q 最常匹配的 GT v(q) 做几何监督。h≠v 时同一查询可能学甲的分数、乙的框。这是源码允许的现象，**不是已发生的错误**；GO 可能抵抗末层错配。[D-FINE](https://arxiv.org/abs/2410.13842)与[Stable Matching](https://openaccess.thecvf.com/content/ICCV2023/papers/Liu_Detection_Transformer_with_Stable_Matching_ICCV_2023_paper.pdf)已有相关机制，不称首创。[MH-1 已存末层输出](https://github.com/luqie0106/multimodal-object-detection/blob/e7fb46572f3d0335305d24eda8da0fd090ec61fc/research/r25_b/RESULT.md)不含所需逐层指派，不能以预测名次替代。

- **仅提议冲突审计，不提议现在训练。** 先查原生逐层记录，缺失才另批一次 F_A 末次 EMA 在 A700 原训练器去强增强阶段的一轮无更新回放，固定 seed0、batch2、BF16 前向、FP32 loss；隔离副本，按 query 行和增强后 GT 行追踪，去 DN，沿用实际 GO 平局输出。记录 h≠v 数、同类/异类、平票与严格多数。对末层正匹配框，在 detached FP32 的 cxcywh 上求 L=5L1+2(1−GIoU) 对 h 或 v 的梯度；只算输出空间，不回传模型。若 h≠v 且两梯度内积<0 的实例不足末层正例 1%、不足 25 个不同场景或其中 IoU(h)≥.75 不足 20 个，任一即停。运行时 use_uni_set 非真或身份错误亦停；支持不足只否决短训投入，不推断全程无冲突。预估 350×(7217/17500) 秒近似原训练成本，加 60 秒启停×1.2；上限 GPU 5 分、CPU 9 核分、墙 8 分、RAM 9 / reserved 6.5 / 新盘 .10 GiB，首 20 批计入、超限停。
- **若有支持且另批。** 两臂从同一 F_A EMA 重置优化器、EMA 和时钟；冻结 backbone/encoder 及其运行缓冲，仅训练原解码器，保留 DN 和原生辅助损失。C 原目标；E 唯一变化为凡末层已配对的 q 统一用 h 取代 GO 的 v，其余不变。所有消费 GO 的回归及 FGL 共用同一映射、相同查询数及分母；不要只改末层而污染[跨层缓存](https://github.com/Intellindust-AI-Lab/EdgeCrafter/blob/d8752b75c9beaecfcdd0e5cd207bae3b6946ae23/ecdetseg/engine/edgecrafter/criterion.py#L221-L247)。拟定两臂各 2 轮 700 步（总计 1,400），A700 去强增强、seed0、batch2、BF16/FP32、原 AdamW β=.9/.999、WD=.000125（norm/bias 0）、clip=.1，全部可训组恒定 1e−5、EMA=.99，连续终点。仅评估短尾修正，不能代表全量重训。两臂合计另估 GPU 22 分、CPU 40 核分、墙 42 分、RAM 9 / reserved 6.5 / 新盘 4 GiB，含 1400×.412 秒、两次 B 导出、控制与至少两成余量；非实测。该次选不与 §B 叠加。

## 3. 不让单模或代理收益代替正式 AP

[复用原生 F/R/D 与评分](https://github.com/luqie0106/multimodal-object-detection/blob/b3ddd801788f38001404415075f8b9859369b11b/research/practical_ap/REUSE.md)仅取全 B700，非 H₁。F、R、D 同源顺序，.001、类内 NMS70、WBF .75、2:4:4、Top100，复现 W0 43.301306%；R/D 不动。按 E05 正式重匹配，290 场景有放回 600 次，seed 20261207，原五折。§B 原门：单模 mAP 不降、三族 W 等权替换 ΔmAP12≥+.10 pp、配对 95% 下界>0、≥4/5 折正、ΔmAP10>0、ΔAP50≥−.10、ΔAP90+ΔAP95≥0、逐图截至两侧较短长度后差>0。M 仅在另获相应批准后作诊断，不以结果择优。次选若获批则同样同时胜历史 F 和普通短训 C，重采样内重取较强参照；未过门不调参。逐阈值保留原生独有→旧池已覆盖→实际新增、旧 TP 损坏、取胜行/同簇变化、NMS 与 Top100 流失。只有 AP 改善而无独有净救回，不能声称独有定位机制。B700 为反复使用的开发域，绝非独立确认或线上收益。
