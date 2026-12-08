# R46 11GB 服务器准入报告

2026-12-09 更新。AutoDL RTX 2080 Ti（11,264 MiB，SM 7.5，驱动 535.98）已完成 ECDet-X 工程准入和随机初始化的 **50 轮 RGB1024 内部实验**。固定末轮 EMA 的 H600 mAP50–95 为 **24.91%**，训练和评分合计约 **4 小时 26 分钟**。优化和评估使用固定的 Train1400/H600 与竞赛 12 类。外部预训练只做了资产和结构核验。[正式结果与审核事项](#正式训练结果与审核事项)

## ECDet-X 环境和来源

- 原 Python 3.10.8 安装的 Torch 退出码为 0，依赖安装退出码为 1。错误是 SciPy 1.16.0 要求 Python 3.11 起。保留原环境和安装日志，在独立前缀下创建 Python 3.11.18。新环境的 Torch 2.6.0+cu124、Torchvision 0.21.0+cu124、NumPy 2.0.1 和 SciPy 1.16.0 安装、pip check 与导入均退出 0。
- 固定 EdgeCrafter 提交为 [d8752b75c9beaecfcdd0e5cd207bae3b6946ae23](https://github.com/Intellindust-AI-Lab/EdgeCrafter/commit/d8752b75c9beaecfcdd0e5cd207bae3b6946ae23)。服务器源码压缩包 SHA-256 为 f3547655a80f3e9ca73251ce729e5f227c92a7e405938ebbde1492a924ac10d3。源码包无 Git 元数据，安装、训练入口、配置、算子和位置编码文件以 CRLF 转 LF 后的 Git blob 与固定提交比对。
- 官方 Objects365→COCO 资产在服务器的大小为 200,357,826 字节，SHA-256 为 be9c77cd4def8aadd0cc679944ba57412f363de2d44f7c6b900289e61316314c，与交接哈希一致。官方 COCO-only 备选已在本机获取，200,304,616 字节，实际 SHA-256 与 release 元数据 c87394be021b573fd8e25969b85a8670127120c9d0209ac7807fbadae1a5cec6 一致。[官方模型表](https://github.com/Intellindust-AI-Lab/EdgeCrafter/blob/d8752b75c9beaecfcdd0e5cd207bae3b6946ae23/README.md) · [COCO-only 发布](https://github.com/capsule2077/edgecrafter/releases/tag/edgecrafterv1)
- EdgeCrafter 在固定版本的许可中将代码、配置和权重限于非商业用途，商业使用需单独许可。赛规整理要求使用官方数据，现有材料没有明确外部预训练豁免。Objects365→COCO 和 COCO-only 的比赛使用资格均待确认，COCO-only 仅移除了 Objects365 检测预训练阶段。[EdgeCrafter 许可](https://github.com/Intellindust-AI-Lab/EdgeCrafter/blob/d8752b75c9beaecfcdd0e5cd207bae3b6946ae23/LICENSE.md) · [竞赛约束](../../COMPETITION_REQUIREMENTS.md#4-竞赛约束)

## 1024、类别和坐标

- 训练和验证的 Resize 固定为 1024×1024。训练先按官方比例把 Mosaic 单片改为 512，保留操作顺序、Mosaic 的启用窗口与 ImageNet RGB 归一化参数。关闭 collate MixUp 以避免 batch 1 自混合。两种 batch 使用相同的 MixUp 设置、固定尺寸和数据路径。单轮探针将 stop_epoch 限定为 1，恢复的少量真实更新进入上游的弱增强阶段。
- ECViT 的 patch stride 为 16，RoPE 使用当前特征高宽，1024 输入的 patch grid 为 64×64。真实训练捕获的三层特征为 128×128、64×64、32×32，HybridEncoder 动态位置编码为 1×1024×256。推理的 HybridEncoder 使用按固定 1024 尺寸构造的位置缓存。H600 推理验证 decoder anchors 为 1×21,504×4，valid mask 为 1×21,504×1。[ECViT 实现](https://github.com/Intellindust-AI-Lab/EdgeCrafter/blob/d8752b75c9beaecfcdd0e5cd207bae3b6946ae23/ecdetseg/engine/edgecrafter/ecvit.py) · [HybridEncoder 实现](https://github.com/Intellindust-AI-Lab/EdgeCrafter/blob/d8752b75c9beaecfcdd0e5cd207bae3b6946ae23/ecdetseg/engine/edgecrafter/hybrid_encoder.py)
- 训练和导出统一为比赛类 ID 0–11，关闭 COCO 类别 remap。已核对 Train1400/H600 清单、COCO JSON、图像和标签，两个切分的图像条目零重叠。真实 1920×1080 H600 图像上，官方 postprocessor 的宽高顺序、类别选择和 cxcywh 回映均匹配独立计算，最大像素差为 0。
- Objects365→COCO 权重的 775 个源张量通过 CPU 内存严格载入审计。允许迁移的类别张量共 11 个，涵盖 encoder score 的 weight/bias、4 个 decoder score 的 weight/bias、denoising embedding。迁移同名 person、boat、bicycle、car 四行，其余八行保持目标初始化，denoising padding 留在第 12 行。640 尺寸的 8,400 anchors 及 mask 由 1024 架构生成的 21,504 行替换。其余张量按原值继承，严格加载无缺失、额外或未解释的形状差异。审计没有保存迁移权重或使用竞赛图像。

## RTX 2080 Ti 实测

Torch wheel 包含 sm_75，九项 CUDA 算子在 FP16 autocast 中通过前后向。包括原生变形注意力、decoder MSDeformableAttention、grid_sample、SDPA 及 multihead attention。原生变形注意力在该 AMP 路径返回 FP32，单独的 FP16 grid_sample 返回 FP16。设备未报告原生 BF16。

| 阶段 | 实际更新 / 批 | GradScaler 跳步 | 图/秒 | 峰值 allocated / reserved |
| --- | ---: | ---: | ---: | ---: |
| 1024 batch 1 短测 | 3 / 8 | 5 | 1.46 | 2.70 / 2.77 GiB |
| 1024 batch 2 短测 | 4 / 8 | 4 | 2.30 | 4.46 / 4.68 GiB |
| 1024 batch 2 完整一轮 | 695 / 700 | 5（0.71%） | 3.52 | 4.51 / 4.73 GiB |

三阶段均验证了真实检测 loss、有限非零梯度、optimizer 参数变化和 EMA 更新。各次探针独立随机初始化，短测从 GradScaler 65,536 起步。完整一轮的跳步发生在从 0 开始计数的 step 0–3 和 144，最终 scale 为 2,048。完整一轮耗时 397.64 秒。FlatCosine 的前 2,000 个迭代用于 warmup，本轮末 backbone LR 为 3.05375625e-7，其余为 6.1075125e-5。以上准入观测覆盖 warmup。

首次 checkpoint 恢复已精确载入状态，但唯一一次更新被 GradScaler 跳过，保留退出码 1 和失败回执。使用同一检查点重试，在有限的真实批内以一次成功更新收尾，退出 0。模型、EMA、optimizer、scaler 和 epoch 状态分别精确核对了 775、776、2,188、5 个状态项及 epoch 0。恢复峰值 reserved 为 4.89 GiB。

固定一轮 EMA 在 H600 导出 600 图、180,000 个候选，耗时 37.68 秒，峰值 reserved 0.49 GiB。统一比赛评分器按每图最多 100 框计分，覆盖 4,028 个 GT，mAP50–95 为 0.00199%，AP50 为 0.01145%，AP75 为 0.00000%。随机初始化的一轮结果用于验收生命周期。该结果不进入 V35–V38/R45 强池排序。

## 正式配置与资源预算

首选内部候选为 RGB1024、batch 2、FP16 AMP、梯度累积 1，按实测采用常规反向传播。以 50 轮作为申请预算，完整一轮实测 6.63 分钟，线性外推为 5.52 GPU 小时。若每轮都导出同规模 H600，外推合计约 6.05 小时。申请保留 7 GPU 小时，覆盖写盘、I/O 波动及固定末轮评测。50 轮与 7 小时分别是拟定轮数和申请预算。

50 轮方案的起始参数为 AdamW、backbone LR `2.5e-6`、其余 LR `5e-4`、weight decay `1.25e-4`，沿用准入配置的零衰减参数组、FP16 GradScaler、EMA、固定尺寸和关闭 MixUp。以 700 步/轮计算，warmup 为 2,000 步，`flat_epoch=24` 与 `mosaic_epoch=24`，`stop_epoch=48`，余弦衰减至基准 LR 的 0.5 倍，末两轮使用弱增强。正式作业启动前按随机初始化完成了有界更新预检。

准入 YAML 固定为 1 轮。完整一轮验证使用有界更新入口和原生 solver 状态，最小恢复覆盖精确状态加载及随后的真实更新。后续使用固定末轮评测时，需要让训练入口在停增强边界继续当前状态并保留末轮 checkpoint。固定上游 `ECSolver.fit` 在该边界读取 H600 选出的 `best.pth`，且在弱增强阶段停止写 `last.pth`。[固定版本 solver](https://github.com/Intellindust-AI-Lab/EdgeCrafter/blob/d8752b75c9beaecfcdd0e5cd207bae3b6946ae23/ecdetseg/engine/solver/ec_solver.py)

独立 ECDet-X Python 环境占用 6.1 GiB，含 EMA、optimizer 与 scaler 的单轮完整检查点为 799,504,146 字节。额外每保留一份同结构完整检查点，预算约 0.75 GiB。

赛事方确认具体外部预训练版本、且模型许可覆盖用途后，按同一 1024 batch 2 参数验证该权重的严格迁移及短更新。本次获准启动的是随机初始化的 RGB 内部实验。该准入只覆盖 RGB 候选，最终多模态方案应按赛事要求使用相应模态。[竞赛约束](../../COMPETITION_REQUIREMENTS.md#4-竞赛约束)

## 正式长训启动

2026-12-08 13:29:17 UTC 在 AutoDL 启动 ECDet-X RGB1024、batch 2、FP16、50 轮。种子 46，Train1400，随机初始化。启动回执确认首轮进入实际 optimizer 更新并已达到 100/700 步。按准入吞吐预算 5 小时 40 分钟至 6 小时，训练进程超时上限 7 小时。

正式入口使用上游逐轮更新函数，在第 49 轮切换弱增强时沿用当前状态。每轮原子保存完整 `last.pth`，保留第 10、20、30、40 轮周期检查点。第 50 轮完成后的同一文件通过 `final.pth` 固定，随后自动导出并评分 H600。H600 只用于固定末轮的内部评估。

预检目录为 `/root/autodl-tmp/r46/formal-preflight-Wl9bTagR`，退出码 0。warmup 与末轮弱增强各取 12 个真实批，分别完成 7 和 10 次 optimizer 更新，峰值预留显存 5,045,747,712 字节。预检重新载入带有模型、EMA、optimizer、GradScaler 和零基末轮号 49 的检查点。正式目录为 `/root/autodl-tmp/r46/formal-ecdet-x-rgb1024-s46-4Haq0JWO`，launcher PID 13782。目录保存部署哈希、有效配置哈希、`stdout.log`、`stderr.log`、`epochs.jsonl` 及完成后写入的 `exit_code.txt`。[正式配置](../../../tools/teammate/r46_admission/ecdet_x_1024_mmd_formal.yml) · [训练入口](../../../tools/teammate/r46_admission/train_ecdet_formal.py)

## 正式训练结果与审核事项

北京时间 12 月 9 日 01:55:44 写入 H600 评分回执，距启动约 4 小时 26 分 27 秒。完成 50 轮、35,000 批，实际 optimizer 更新 34,977 次，GradScaler 跳过 23 次（0.066%）。逐轮训练累计 15,823.75 秒，平均 5 分 16 秒/轮，峰值预留显存 4.79 GiB。正式作业、H600 导出及评分退出码均为 0。

| 固定末轮 H600 | 第 50 轮 EMA |
| --- | ---: |
| mAP50–95 | **24.91%** |
| AP50 | 41.01% |
| AP75 | 25.61% |

600 张图像共导出 180,000 个候选，评分覆盖 4,028 个 GT。导出耗时 38.80 秒，评分耗时 1.22 秒。评估固定使用第 50 轮 EMA，训练期间未根据 H600 选择检查点，也未使用 Test1000。该结果来自单种子、RGB 输入的内部实验。现有证据支持 11GB 工程可行性，强池互补性与融合增益待验证。

- 正式检查点 `final.pth` 为 799,483,448 字节，SHA-256 为 `aa940b7eea3759679eb9814ad43a753f035bf346657c0b737ad27355d36db89f`。
- H600 候选 SHA-256 为 `d4b74c2afba66e4756bdd9cb3fbe83a2db11bf22727fb5159dfccab59f102eca`。完成、导出和评分回执中的检查点哈希一致，导出与评分回执的候选哈希一致。数据、预测和权重留在服务器。提交审核时 AutoDL 重连失败，本节依据作业完成时读取的服务器回执，文件本体未在此次送审时重新哈希。
- 请队长确认是否将 R46 保留为 11GB 可复现的 RGB 对照，以及是否批准基于缓存的固定 H600 强池配对增益验证。建议先用现有结果做对照，实际融合增益验证后再决定是否转入主线。外部权重的赛事资格仍待明确。

## Co-DETR 备选

- 从官方 Drive 下载了 `co_deformable_detr_swin_base_3x_coco.pth`。本机校验为 507,000,751 字节，SHA-256 为 `56b80502c1b57cd8ffe272c66fb005158d4a25243102dd1a4396d98d5af7b2ba`，与社区镜像公开的哈希一致。官方表给出 Swin-B、36 轮、300 queries、COCO AP 57.5，配置使用 ImageNet-22K Swin-B 初始化。外部预训练的比赛使用资格待确认。[官方权重](https://drive.google.com/file/d/1uX-9_Eb38FBjyA5HCkEeBwm_TWRRMAFX/view) · [固定版本配置](https://github.com/Sense-X/Co-DETR/blob/26653521e47157fdd819e764b4bb949057ea9f3b/projects/configs/co_deformable_detr/co_deformable_detr_swin_base_3x_coco.py) · [社区哈希](https://huggingface.co/dronefreak/co-deformable-detr-swin-b-3x-coco)
- 两次下载阶段分别遇到低速 PyPI 和低速 PyTorch CDN，两个 launcher 均保留退出码 143。复用第二次创建的独立 Python 3.7.11 前缀和 25,466,880 字节下载进度，镜像续传通过官方索引的 Torch 与 Torchvision SHA-256 核验。Torch 1.11.0+cu113、Torchvision 0.12.0+cu113、MMCV 1.5.0、MMDetection 2.25.3 的安装和 `pip check` 退出 0，环境占 4.1 GiB。[官方 PyTorch 索引](https://download.pytorch.org/whl/cu113/torch/) · [安装与算子回执](CODETR_RECEIPTS.json)
- 首次 SM75 算子探针退出 1。原生变形注意力 FP32 前后向通过，Half 输入触发内核不支持错误，ROIAlign 探针使用关键字参数触发旧版 `apply` 签名错误。新目录重试退出 0，ROIAlign 改用位置参数。显式 Half 限制仍在回执中。真实 `MultiScaleDeformableAttention` 模块改为局部 FP32 后，外层 FP16 AMP 的输入和输出均为 FP16，采样偏移、注意力投影和外层投影均得到有限非零梯度，ROIAlign 前后向与 NMS 前向也通过。[FP32 注意力适配](../../../tools/teammate/r46_admission/codetr_fp32_attention.py)
- Swin-B 36 轮保留为首选备选。下一道门槛为 1024、12 类、真实 batch 1 的整模型更新及显存计量。该配置可在 Torch AMP 下用 `FP32MultiScaleDeformableAttention` 替换 encoder 和 decoder 的 MMCV 变形注意力类型，保留 FP32 参数。当前回执覆盖独立环境和合成算子，整模型资源预算待实测。若 Swin-B 超出 11GB，再用同一门槛评估官方 Swin-T 36 轮。[官方模型表](https://github.com/Sense-X/Co-DETR/blob/26653521e47157fdd819e764b4bb949057ea9f3b/README.md#co-deformable-detr)

## 回执

AutoDL 主目录为 /root/autodl-tmp/r46/admission-install-20261208T045200Z-YDgtr2。阶段目录分别保留 stdout.log、stderr.log、exit_code.txt 和 JSON。原安装失败及其 10 份日志独立保存在本机。后续阶段日志、回执、配置和部署哈希已打包并复制验证，归档 ecdet-admission-evidence.tar.gz 的 SHA-256 为 1738a7ee404967b5087a28b1e026291cc525c9c7b77d1a9c37cdb4da38338d72。单轮检查点 SHA-256 为 07f610d5da3961152a4b8e3d411d86368c92b400dadd75892d7dfb4f8c9b0dd2，H600 候选 SHA-256 为 b0a66bde9fe711881380161a673086a0165c26b38cae16aeca247a07e23cb6d1。汇总回执随分支保留，原始归档、数据、运行产物和权重保存在 Git 之外。[实测回执](ECDET_RECEIPTS.json)

准入脚本、适配配置与上游许可随分支提交。ECDet-X 部署时将准入配置放在 prep/configs/ecdet，同目录复制固定上游的 ecdet.yml，旁侧 dataset 目录复制 coco.yml。run_stage.sh 接收 attempt 根目录、全新的 stage ID、动作及该动作参数。已部署脚本和恢复重试版本的精确字节保存在归档中。Co-DETR 探针与适配文件放在同一目录，run_codetr_sm75.sh 接收全新的阶段目录、Python 前缀、探针路径和安装退出码文件。[准入入口及许可](../../../tools/teammate/r46_admission)

本机已验哈希的 Swin-B 与 ECDet-X COCO-only 权重通过 SSH 同步到独立的 `/root/autodl-tmp/r46/assets-verified-ZWhtyuRA`。后台复核 `verify.exit` 经检查为 0，两份服务器副本已通过校验，明细保存在 `verify.stdout.log` 和 `verify.stderr.log`。
