# R45 LT-DETR ConvNeXt 研究与实施

2026-12-05 JST。用户授权通过工程准入后直接训练；仅天选 RTX5050 Laptop 8GB，Normal 优先级。保留 V35 正式最佳及全部历史资产，不重做 R44，不使用 Test1000 调参或自动提交。

## 官方依据与模型选择

[官方源码审查](MMD_R45_official_audit.md)核实完整 COCO 模型注册、架构、头迁移、依赖及许可。选定 LightlyTrain **0.18.0 / `0d0ec65bea3ef952ae51f93440d9986333dc5b79`**：该版本保留旧 LT-DETR ConvNeXt 检测器并提供原生梯度累积；不是改用 LTDETRv2 ECViT。关键安装源码需与[固定摘要](../research/r45/upstream_identity.json)相符。

准入顺序 Large → Base → Small，以实际 1024 显存、吞吐和训练质量代价决定，不按参数量排除 Large。三档完整 COCO 权重官方 URL、准确字节数、SHA 和目标目录见[权重清单](../research/r45/weights.json)。下载与传输由用户负责，训练入口缺文件即报错，不自动下载。

Large 已在天选核验：920562163 bytes，SHA `03fe6750392daf3ecd32bbab3f144bd5c4d6cdc8bd75635f9e1c5e296e7dd8b0`。Base/Small 官方 HEAD 分别484525506/331388979 bytes；目标端状态另行核验。

## 已完成的工程准备

- [独立环境回执](evidence/r45/environment.json)：Python3.10.20，Torch2.7.1+cu128，torchvision0.22.1+cu128，LightlyTrain0.18.0，pip check退出0。R45 venv只显式读取R11固定runtime包目录，新依赖写入R45；未改Fusion/R11环境。最初system-site继承暴露了Fusion不同Torch版本，已在安装阶段修正，错误尝试保留原日志。
- 普通 `*-ltdetr` 别名只保证架构，三个 `*-ltdetr-coco` 别名才绑定完整 COCO 检测权重。入口核验实际权重 SHA，使用完整 COCO 初始化。
- 官方80→12 hook只截取前12类，不能表达MMD类别语义。R45显式重置encoder/decoder score heads及denoising class embedding；逐key检查其他骨干、encoder、decoder和定位参数与COCO源张量完全相等，缺失/多余/不等键立即失败。live与EMA分别留真实加载回执。
- 0.18的官方activation checkpointing未覆盖ConvNeXt检测训练。R45以nonreentrant、preserve RNG逐Block重计算，保持完整骨干可训练；实际梯度及参数变化在准入核验。AdamW禁用foreach以降低临时显存，不改其数学更新。
- 真实Train1400/H600复用冻结COCO及原始RGB，核验split/annotation摘要，并抽取最稀疏及最密集真实训练图逐框对照原标签、图像及标签摘要。训练张量严格 `(1,3,1024,1024)`、类别0～11、有限归一化cxcywh。
- [CPU接续预检](evidence/r45/evaluation_preflight.json)在天选Fusion环境退出0：600图/4028 GT、21个冻结源、五个32维头与五个V30 35维OOF头实际按SHA加载；无GPU前向、无Test读取。该回执仅证明评分资产和接口，不等于GPU或最终候选已通过。

## 准入与拟定正式配方

[固定协议](../research/r45/protocol.json)。准入为真实1024、batch1、累积16：两个optimizer边界保存并退出，fresh process恢复后再两个边界；共64个真实microbatch，包含开启的原生photometric/zoom-out/IoUcrop/hflip。然后验证原生4图全query/class导出。

正式候选拟用完整骨干、固定1024、batch1/accum16、有效batch16、BF16 mixed。无需GradScaler，因此不存在动态AMP跳步；非有限损失/梯度立即失败。原生AdamW和FlatCosine，参考batch32 LR=5e-4，原生平方根缩放后detector LR约3.5355e-4、backbone乘0.05约1.7678e-5。warmup262成功optimizer边界、flat3150、尾段700，总6300边界=100800次source呈现=72个Train1400样本量。保留原生增强阶段，固定尺寸；不启用scale jitter/mosaic/mixup/copyblend，避免b1自混合和低于1024输入。EMA decay0.9999、warmup2000。

原生quadratic warmup第一边界实际LR为0，后续逐步增加；不把第一边界零参数变化误判为路径切断。准入短warmup验证实际参数移动；正式前段记录每边界实际LR、Adam state step、EMA updates、scheduler step、累计microbatch、损失、探针梯度及参数变化、CUDA allocated/reserved/free。连续失去更新触发错误。

每175边界保存完整last状态和EMA导出，约每5个样本量轮次做H600诊断（437边界），固定Final72 EMA为主要读出，原生H600-selected Best EMA为次要读出；不依赖早期H600低分停训。原生状态恢复optimizer、scheduler、EMA并补充Python/NumPy/CPU/CUDA RNG；原生shuffle loader恢复时重新开迭代器，**不声称逐样本或bitwise重放**。

## 运行与接续

[Windows launcher](../research/r45/launch.ps1)通过无执行时限计划任务运行，SSH断开后继续；独立stdout/stderr、分阶段及总exit_code，Normal优先级，保持系统唤醒。每次attempt保存源码摘要；旧失败不覆盖。

当前准入目录：`C:/Users/96451/projects/mmd/runs/ops/r45/large-1024-03/`。`logs/admit-save.*`、`admit-resume.*`、`admit-export.*`与`admission.exit_code.txt`标识准入状态；真实证据在`admission/{pretrained,data_identity,optimizer_identity,restore_receipt,checkpoint_receipt,train_complete}.json`及`load_receipts.jsonl`、`updates.jsonl`。通过[验收入口](../research/r45/accept.py)才生成`admission/accepted.json`并允许正式启动。先前01/02仅在下载阶段失败，无GPU准入结论；保留日志。

正式完成后同一worker顺序检查训练退出码，导出Final/Best H600，再运行[统一评分与固定互补研究](../research/r45/evaluate.py)。原生缓存枚举300 queries×12类、阈值0、无TopK/NMS，只剔除clip后无效框；保留FP32、checkpoint SHA、候选SHA及选择偏差。评分记录原生单模AP50–95/AP50/AP75/AP90/AP95及逐类结果，比较固定WBF add4及V35对应V30无Full历史代理的扩展候选路径。

35维V35头只学过WBF/C4/Best三种kind，不把LT伪装成某个已知kind；在该路径经WBF注入LT。另用32维kind-independent冻结OOF头评价直接LT原生候选扩展，并比较完整raw与派生top300。记录高IoU独有GT几何覆盖与最终结果仍覆盖的数量，不把它混同AP或精确候选row血缘。H600历史选择与共享场景局限、Full代理到V35生产的分布变化均披露；最终价值仍需后续真实比赛验证，当前不自动提交。

## 当前证据边界

GPU准入结果、实测峰值与吞吐、正式训练是否启动将在获得真实回执后更新。当前环境/静态/CPU资产检查不能代替这些结果。训练许可依据与分发时需要遵守的Lightly AGPL/Meta DINOv3条款见官方审查报告；本轮私有非商业训练未被许可阻塞，后续权重或源码分发需保留相应许可。
