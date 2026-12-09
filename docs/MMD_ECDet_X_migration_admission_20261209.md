
# ECDet-X 迁移与准入报告

日期：2026-12-09。研究基线为 `origin/main` `9c3c1d06c3be3bbb4aa4711f2e958e929fdbb2f5`。队友来源为 `origin/route2-teammate` `c52cf8d363d4c633c08af74a107ec5ed699af1fd` 与 `origin/work/route2-r46-11gb-admission` `62481357a6e738641a34318c07622c1d9ad47e57`。

## 当前结论

ECDet-X 仍值得作为最后一个新架构亲本尝试，但现有 R46 的 50 轮结果不是预训练 ECDet-X 的能力上限：那次训练从随机初始化开始，H600 mAP50–95 为 24.91%。R46 对官方权重只做过 CPU 结构审计，没有把它加载进正式训练器。

本轮已在天选确认可运行 Blackwell 的既有 Python 环境，并从固定官方 pin 取回、解压 EdgeCrafter 源码。官方权重已由现有 WAP VPS 下载，WAP、Mac和TX canonical路径均核对为200,357,826 bytes、SHA256 `be9c77cd4def8aadd0cc679944ba57412f363de2d44f7c6b900289e61316314c`。同一条Mac→TX rsync（session 94111）已退出0，传输1个文件、200,357,826 bytes，并已以不覆盖方式建立canonical路径。CPU准入第1次因脚本传错source archive文件名退出1，未进入模型加载；正确文件为`EdgeCrafter-d8752b75.zip`。失败回执保留，第二次使用全新目录运行。

## 最终准入结论（2026-12-09 夜，Claude 接管 Codex 后收口）

**工程准入链路全部通过，没有放宽任何数值门槛；正式 50 epoch 长训未启动，等待独立审查和用户明确授权。** 本节与下文“GPU 准入合同”不一致处以本节为准：实际路线是 BF16 autocast + FP32 criterion，FP16 已证实不稳定并放弃。

### 通过项

| 准入项 | 结果 | 回执 |
| --- | --- | --- |
| 官方权重身份与严格加载 | 200,357,826 B，SHA256 `be9c77cd…314c`；775 状态项、762 个非头 tensor、49,818,446 非头参数 100% 载入；11 个新 12 类头共 18,748 参数；6 组 optimizer 参数各归属一次 | [cpu_load_summary.json](evidence/ecdet_x_20261209/cpu_load_summary.json) |
| 1024 / batch2 / BF16 + FP32 criterion 真实训练 | 有效 optimizer/EMA 更新、raw loss 与梯度有限、无 GradScaler | [tx_bf16_final04](evidence/ecdet_x_20261209/tx_bf16_final04/admission_receipt.json) |
| checkpoint 恢复 | 原 `1e-4` 门槛未放宽；model/EMA 最大差 2.33e-10，optimizer 最大差 5.91e-6；RNG 与计数一致；合法 `±Inf` anchor 屏蔽值位置逐一匹配并计零，NaN 仍拒绝 | 同上 |
| H600 8 图子集导出（final06） | 退出码 0，300 query × 8 图 = 2400 行；image_id、文件名与子集标注一一对应，类别 ID 均在 0–11 | [tx_export_final06](evidence/ecdet_x_20261209/tx_export_final06/complete.json) |
| 统一评分器 | `e05_competition_eval.score_competition` 已执行并落盘 | [subset_score.json](evidence/ecdet_x_20261209/tx_export_final06/subset_score.json) |
| 归档 | tar 800,286,720 B，SHA256 `6ea988ed…9151`；各成员重读校验通过；checkpoint SHA `7ae0a32e…f8ca` | `bundle_manifest.json`、`large_artifact_sha256.txt` |

**8 图评分不是模型指标。** 8 图、64 个 GT 框的 mAP 全为 0.0，最高置信度仅约 0.007–0.009。这符合刚迁移的随机 12 类分类头只经过约 4 次近零 LR 更新的状态，只能说明导出、坐标、评分、归档链路能跑通，不能解释为 H600 性能、模型质量或科研收益。因为 AP 恒为 0，评分链对“非零 AP”的方向敏感性没有被这次导出直接检验；坐标方向的证据来自下面的原生/独立后处理逐元素对照（最大差 0.0），而没有做“用 GT 当预测”的评分器自测。

### 实际失败原因与修复（回执均保留，没有改写）

| 尝试 | 失败原因 | 处理 |
| --- | --- | --- |
| CPU stage_02 | 有效配置与冻结 R46 全量微调配方不一致（ValueError） | 配置 overlay 重生成后 stage_03/04 通过 |
| FP16 01 | 空闲 GPU 检查把 12 MiB / 12% 的待机读数判为非空闲 | 回执保留；fp16-02 已越过该检查 |
| FP16 02 | FP16 DDF 的相等教师项在 sum 中溢出，`loss_ddf_dn_3` 非有限 | criterion 改 FP32，保留梯度（source-guarded-04） |
| FP16 03 | 前向 `pred_logits` 非有限，FP16 仍不稳定 | 放弃 FP16，改 BF16，不再尝试其他精度 |
| BF16 01 | 配对重放判定在 pair 0 发散 | 比较器此前未处理合法 `±Inf` anchor 屏蔽位，修正比较器，门槛不变；原 probe 只读保留 |
| BF16 recovery 02/03 | source 回执未绑定 BF16/Test1000 边界；比较分支变量未初始化（UnboundLocalError）等脚本缺陷 | 修脚本后 `root-final04` 通过 |
| 导出 final04 | `No module named engine`，在加载模型前失败 | 导入前把固定源码根加入 `sys.path` |
| **导出 final05** | `native PostProcessor disagrees with independent top-300/size projection`，GPU 仅占用 3.88 s | **见下** |

### final05 根因与修复

独立参考实现把 `orig_size` 当成 `[h, w]`，缩放向量用了 `(h, w, h, w)`。固定上游 `coco_dataset.py:177` 写的是 `orig_size = [w, h]`，原生 `PostProcessor` 用 `orig_target_sizes.repeat(1, 2)`，得到 `(w, h, w, h)`，与 `cx,cy,w,h → x1,y1,x2,y2` 的 x/y 顺序一致，所以**原生后处理没有错，错在参考实现的宽高顺序**。该检查只对非方形图运行，此前 1024×1024 路径从未触发；H600 子集全是 640×360，第一次执行就暴露。

排查中排除了 sigmoid/类别展开、Top-300 同分、query/类别索引映射和 cxcywh→xyxy：labels 逐元素相等，scores 在 `rtol 1e-5, atol 1e-6` 内一致，只有 box 不一致。

- CPU 对照（[postprocessor_cpu_repro.py](evidence/ecdet_x_20261209/tx_export_final06/postprocessor_cpu_repro.py)，天选 CPU，随机张量，640×360）：旧参考最大 xyxy 差 239.59 px，修正后为 0.0。
- 修改只有 `export_score_archive.py` 的参考缩放向量，一致性检查、门槛（`rtol 1e-5, atol 1e-4`）和原生后处理均保留。
- final06 在真实 checkpoint 上通过，图像 1（640×360）的 `max_abs_xyxy_delta` 为 0.0。检查每次导出只对首个非方形图执行，所以只覆盖这一张。

### 实测资源与长训预算

实测来自 `root-final04` 恢复准入与 final06 导出；本节后面的外推带明确不确定度。

| 项目 | 实测 |
| --- | --- |
| BF16 单步（batch2，1024） | 0.4217 / 0.420 s，约 4.75 img/s；只有两步，复用已缓存的同一 batch，**未含 dataloader 与 mosaic**，且处于 warmup 近零 LR |
| 训练 CUDA 峰值 | allocated 4,763,178,496 B（4.44 GiB），reserved 5,293,211,648 B（4.93 GiB），8 GiB 卡留约 3 GiB 余量 |
| 训练主机内存 | cgroup 峰值 5,354,565,632 B（4.99 GiB，上限 8 GiB），进程 RSS 峰值 5,163,433,984 B，swap 0 |
| 导出（8 图，BF16） | CUDA allocated/reserved 457,856,512 / 564,133,888 B；cgroup 峰值 2,181,914,624 B；稳态约 0.065 s/图 |
| GPU 准入账本 | 77.14 s / 600 s；13 / 24 次 batch 尝试，其中导出阶段 2.92 s |

50 epoch 预算（这些是**外推，不是整轮实测**）：

- 训练：1400 图 / batch2 = 700 步/epoch，50 epoch = 35,000 步 × 0.421 s ≈ **4.1 h**。该值缺 dataloader/mosaic、真实 LR 后的变速和 I/O，加 30–50% 余量为 **5.3–6.1 h**。
- 逐轮 H600 验证：固定上游 `fit()` 每个 epoch 末都用 EMA 在 H600 600 图上评估一次。按导出路径 0.065 s/图只有约 39 s/epoch，再加 COCO 评估器与 FP32 criterion，假定 40–120 s/epoch，50 epoch 额外 **0.6–1.7 h**，**此成本未实测**。
- 合计约 **6–8 h**，建议按 8 h 预留，并在开始后用前两个 epoch 的真实耗时重估。epoch 0 要先抽样核对 dataloader 吞吐。
- 该预算不属于上述 600 s 准入账本，正式长训需要用户另行授权 GPU 预算。

### 第 48 轮 Best 回载语义

固定上游 `ec_solver.py` 在 `epoch == stop_epoch(48)` 时执行 `load_resume_state(best.pth)` 并把 `last_epoch` 置为 47，然后训练 epoch 48、49 两轮（无增强阶段）。含义：

- 最终模型**不是**第 49 轮的纯连续续训，而是“H600 上 EMA 最优的那个 epoch 的完整状态 + 2 个无增强 epoch”。若最优不在第 47 轮，之后的若干 epoch 会被丢弃。
- 选轮依据是同一份 H600：`best.pth` 由 H600 mAP 单调刷新。用它选 epoch 再用它报告，会有选择偏差，600 图样本小，偏差方向为乐观。任何后续收益声明都需要一份未参与选轮的数据。
- 回载的是完整 solver 状态（model、EMA、optimizer、scheduler 等）。LR 调度是由恢复的状态还是由 epoch 计数决定，我没有逐项核对，也没有在真实运行中执行过。

### 仍未通过或未验证

- 正式长训入口 `train_formal.py` 只有静态审计（[formal_fit_static_audit.json](evidence/ecdet_x_20261209/formal_fit_static_audit.json)），**没有经过一次完整 epoch 的真实运行**：包括整轮 dataloader/mosaic 吞吐、epoch 末 H600 评估、epoch 边界 checkpoint 与恢复、第 48 轮回载。
- 完整 H600 600 图导出与评分、AP75/90/95、尺寸定位分析、固定强池替换重放均未做；Test1000 全程未读取。
- **官方预训练权重的赛规资格仍待确认**：EdgeCrafter 许可允许非商业研究，但赛规没有明确 O365→COCO 已发布权重是否可用。这一项须由用户/赛方确认，否则正式训练不应启动。
- 学习率 2.5e-6 / 5e-5 / 5e-4 的分组是保守迁移假设，未经 O365→MMD 验证；batch2 远小于官方 batch32。

### 三份研究报告路径

- ECDet-X：`docs/MMD_ECDet_X_migration_admission_20261209.md`（本文）
- 异构响应蒸馏（KD）：`docs/MMD_heterogeneous_response_distillation_20261209.md`
- 激活函数表达：`docs/MMD_activation_expression_research_20261209.md`

KD 与激活函数研究已收口，不在本轮接管范围；ECDet 机器回执在 `docs/evidence/ecdet_x_20261209/`，实现代码在研究分支 `research/heterogeneous-kd-20261209`。

## 权重谱系与使用边界

| 项目 | 已核对信息 |
| --- | --- |
| 架构 | EdgeCrafter ECDet-X，官方结果表中的 O365 配方在 640 输入报告 COCO AP 59.9；这不是 MMD 结果或 1024 结果。 |
| 官方 checkpoint URL | `https://github.com/capsule2077/edgecrafter/releases/download/edgecrafterv1_o365/ecdet_x_o3652coco.pth`，这是官方 EdgeCrafter README 的 ECDet-X O365 行链接。 |
| 历史资产身份 | `ecdet_x_o3652coco.pth`，200,357,826 bytes；先前 R46 下载副本记录 SHA256 `be9c77cd4def8aadd0cc679944ba57412f363de2d44f7c6b900289e61316314c`，当时 Mac 与 AutoDL 副本相同。它是项目侧完整文件哈希，权重发布页未提供独立 SHA。天选下载后必须重新核字节数和 SHA。 |
| 代码来源 | `https://github.com/Intellindust-AI-Lab/EdgeCrafter/archive/d8752b75c9beaecfcdd0e5cd207bae3b6946ae23.zip`，固定提交 `d8752b75c9beaecfcdd0e5cd207bae3b6946ae23`。天选收到压缩包 1,018,958 bytes，SHA256 `a993e375964d476c61cddd81e5ac6cfe233b2b75b6b86a98d97ce4e50cc8606a`；尚未解压逐文件与提交 blob 比对。 |
| 预训练谱系 | 官方将该权重列为 Objects365 预训练版本，release 文件名说明先 O365 再 COCO 微调。R46 报告记录其 checkpoint 仅含 `model` 键，775 个张量，COCO 分类头 80 类，denoising embedding 81 行，锚点来源网格为 640。 |
| 许可/赛规 | [EdgeCrafter 官方许可](https://github.com/Intellindust-AI-Lab/EdgeCrafter/blob/d8752b75c9beaecfcdd0e5cd207bae3b6946ae23/LICENSE.md)允许用于学术研究、教育和 benchmark 等非商业目的，同时要求第三方材料遵循各自许可。当前赛规禁止直接加入外部训练数据，但没有明确已发布的 O365→COCO 预训练权重是否可以使用。该权重资格仍是待解释项，不能把可下载或代码许可当成赛事准入。 |

官方依据：[ECDet-X 模型表与 O365 checkpoint 链接](https://github.com/Intellindust-AI-Lab/EdgeCrafter/blob/d8752b75c9beaecfcdd0e5cd207bae3b6946ae23/README.md)、[比赛约束](COMPETITION_REQUIREMENTS.md#4-竞赛约束)。

## 对旧准入的纠正

队友分支的 `tools/teammate/r46_admission/audit_ecdet_checkpoint.py` 证明权重可在 CPU 上与 1024 配置结构匹配，并执行了严格模型加载；它没有写出转换权重。汇总回执也明确写出 `external_pretraining_used_for_training: false`。同分支的 `ecdet_x_1024_mmd.yml` 设置 `ViTAdapter.skip_load_backbone: True`、`weights_path: null`，而正式入口 `train_ecdet_formal.py` 在创建 solver 后记录 `"initialization": "random"`。正式 50 轮的确从随机初始化开始。

该随机初始化 RGB 实验完成 34,977 次 optimizer 更新；H600 600 图、4,028 GT，mAP50–95 24.91%、AP50 41.01%、AP75 25.61%。它能证明旧 11GB AutoDL 环境下训练/导出/评分链路可运行，不能回答官方预训练是否提升 MMD，也不能回答 ECDet-X 是否补充当前强池。此前的 2080 Ti 11GB 资源数字不得直接当成 RTX 5050 8GB 准入。

## 天选 Linux 实况

读取时刻约为 2026-12-09 16:55 JST。GPU 是 RTX 5050 Laptop，显存 8,151 MiB、Compute Capability 12.0、driver 620.73.04；两次资源快照均见显存 12 MiB、无计算进程、MemAvailable 约 12.67 GiB、memory PSI avg10 为 0、Swap 占用 894 MiB，系统盘可用 204 GiB。

现有 `/home/luqie/projects/mmd/.r45-envs/ltdetr/bin/python` 是 Python 3.10.20、PyTorch 2.7.1+cu128，`torch.cuda.get_arch_list()` 包含 `sm_120` 和 `compute_120`；`pip check` 通过。此环境已有 torchvision、NumPy、SciPy、OpenCV、PyYAML、TensorBoard、Transformers、PyCOCOtools、Pillow、tqdm 与 OmegaConf。固定版 EdgeCrafter requirements 还列出 `calflops` 和 `tabulate`，现有环境缺少它们；尚未通过实际 train/eval import 验证其是否会阻断目标入口，不得为 ECDet-X 擅自安装依赖。较完整的 `fusion` 环境也有 PyTorch 2.7.1+cu128 和 sm_120，但缺 SciPy 等 DETR 训练依赖，不选它作为准入环境。

该版本选择有官方硬件依据：NVIDIA 将 GeForce RTX 5050 列为 CC 12.0；PyTorch 预编译 Blackwell 支持从 2.7/cu128 开始。[NVIDIA Compute Capability 表](https://developer.nvidia.com/cuda/gpus) · [PyTorch 2.7 发布说明](https://pytorch.org/blog/pytorch-2-7/)。R46 使用的 2.6/cu124 只在 SM75 上做过验证，不能移到 RTX 5050。此前已在 RTX 5050 上通过一次约3秒的 FP16 矩阵前后向 smoke，梯度有限且非零；这只验证通用 CUDA/FP16 算子，不是 ECDet-X 模型、训练、显存或导出准入。

训练/验证切分已从队友 RPSB 的 R38 固定配置定位并只读核验：`runs/ops/r38-c3/train/effective_config.yml` 映射到 `runs/data/mmd-r11-coco/train.json`（SHA256 `c5447da8e96a149a91bf7fd6007258b99fa7ba01e26193ce26f785dd50b1c694`，1400 张）与 `val.json`（SHA256 `0c57974a0a4e56f102a8da8deffcb10e99875bccddc73449291139133ade304d`，600 张），类别ID 0–11 与 MMD 顺序相同。RPSB H600 manifest `.e02-split/multimodal_val_30.txt` SHA256 为 `eff91a912bd953f812860ab6747b2c83f575b08ac9cb68e9f9a83ef32db771aa`，600 个名字与 val 注释完全一致；Train1400 与 val/H600 文件名交集均为零，图像路径和合同文件都存在。不得重建随机划分。查找范围没有读取 Test1000 图像或预测。

## 12 类迁移实现

[迁移核心](https://github.com/luqie0106/multimodal-object-detection/blob/80b7bd9/research/ecdet_x/pretrained_init.py)采用 whole-detector checkpoint 初始化，分类头全新初始化，避免把不完整或跨域 COCO 类别映射当成严格同义。12 个 MMD 类别为 `person, boat, animal, seat, sign, bicycle, car, ball, light, garbage can, uav, tricycle`；11 个 encoder/decoder 分类及 denoising 张量均由当前 12 类模型初始化，包括 13 行 denoising embedding 的 no-object 行。

加载器只允许两组例外：上述 11 个类别张量；以及 `decoder.anchors`、`decoder.valid_mask` 两个由目标架构按 1024 网格生成的 buffer。R46 已审计 640 的形状为 `[1,8400,4]` / `[1,8400,1]`，1024 应为 `[1,21504,4]` / `[1,21504,1]`。其余 762 个张量要求 source/target 名称、形状、dtype 一致并逐张量核对加载相等；先以 `strict=True` 加载包含目标初始化值的完整 state dict，再检查所有遗漏和未解释差异均为零。helper 也要求官方文件精确字节数和 SHA。

必须在模型完成 checkpoint 载入后，把 EMA 从 student 完整同步并将 `updates` 置零；对 student/EMA 做逐张量相等检查及全状态指纹。optimizer、scheduler、GradScaler 都用新状态；禁止恢复之前随机初始化的 R46 checkpoint。checkpoint / `run.json` /最终归档都保留 source SHA、初始化模式、加载/跳过张量清单、类别数、输入尺寸、EMA 初值指纹和配置哈希。这样才能证明正式训练真正用了预训练。

固定源码的 `ECCriterion.forward` 在返回前会对所有loss调用 `torch.nan_to_num(..., nan=0)`。只检查criterion返回值无法识别被它掩盖的NaN。迁移准备代码因此对官方源码做隔离副本，并将该单行替换为nan/inf立即抛错；未改动原始解压树。source archive成员逐文件核对和finite/NaN/±inf CPU等价验证都必须在TX运行并记入receipt后，才可准入。训练入口还显式记录FP16 model outputs和criterion loss dtype；当前按pinned上游的FP16前向、关闭autocast计算criterion顺序执行。

## GPU 准入合同

所有阶段使用既有 ltdetr 环境、固定 1024 RGB、AMP、Train1400/H600，日志和 `exit_code.txt` 分开持久化到唯一新目录。训练/恢复准入硬限480秒，导出至多120秒；两段合计不得超过600秒。每阶段在持有共享锁后先查GPU空闲和MemAvailable/PSI/Swap，所有checkpoint、archive和receipt使用新目录且拒绝覆盖。不得加载Test1000、启动正式长训或覆盖已有产物。

1. **CUDA/算子**：验证 5050 CUDA context、FP16 矩阵算子、EdgeCrafter 所需注意力与采样算子的前向/反向。记录 torch/CUDA/driver/compute capability、`arch_list` 和真实出错信息。任何 `no kernel image`、缺模块或自定义 op 编译要求都作为工程阻塞单列；不临时安装依赖。
2. **真实权重 CPU 迁移**：加载官方权重和固定 source，核 SHA、source key/shape、1024 位置网格/anchor、全新12类头；CPU strict-load、762 个非头张量逐张量相等、11 个头与两个 1024 buffer 保留目标初始化状态。保存可读完整 receipt。不得把只验证存在 checkpoint 的审计当作训练加载。
3. **真实训练小段与恢复**：实际1024数据最多24次batch尝试，要求至少2次有效参数更新、raw loss有限、参数有限且EMA只在真实optimizer.step后更新。FP16 GradScaler的梯度overflow允许记录为skip、降低scale并跳过EMA；无scaler非有限梯度和raw loss非有限立即失败。缓存同一真实batch，恢复model/EMA/optimizer/scaler/step及RNG后配对重放；若同一batch连续overflow，可在24次预算内继续降scale重试。首步按pinned ECDet调度器现有“optimizer step后才调LR”的顺序实际记录step前后的LR，不把零LR调度步计为有效更新。分辨率固定1024，batch2 OOM不能以降低分辨率补救。
4. **推理/计分/归档**：用同一初始化模型至少对真实 H600 小子集执行导出，复用比赛坐标/类别输出格式和现有评分器入口，验证 CPU score、manifest、SHA、archive 和 next-stage handoff。若完整 600 图导出可能超总 GPU 上限，限定小子集并明确这是工程合同回执，不冒称正式 H600 性能评分；CPU 的完整 600 评分只有拿到固定 annotation 和候选资产后才另行计量。

准入只回答工程和初始化真实性，不是模型收益证据。当前50 epoch配置只是参考候选，没有证明最优或启动授权。固定EdgeCrafter-X官方配置为backbone lr2.5e-6、其余lr5e-4、weight decay1.25e-4、batch32、50e、warmup2000；`ecdet.yml`基础配置的backbone lr2.5e-5和62e不能误当成X最终值。当前MMD草案保留官方X backbone和新头学习率，将已预训练的non-backbone encoder/decoder/box/FDR组降到5e-5，仅11个全新分类/denoising张量保留5e-4，分成6个互斥AdamW组；实际参数归属和numel仍需真实CPU构造核验。batch2明显小于官方total batch32，预训练non-backbone降10倍是保守迁移假设，不是官方O365→MMD配方或已验证最优；R46旧50e为随机初始化，不能证明全检测器预训练续训稳定。warmup2000占50×700=35,000步约5.7%（2.86个batch2 epoch），只能缓和初期爬坡。完整LR证据和风险记录见[lr_transfer_policy.json](evidence/ecdet_x_20261209/lr_transfer_policy.json)。准入短段记录实际step前后LR、FP16 skip和有效更新吞吐，只作高不确定度的35,000步预算外推；未测整epoch，也不证明5e-4稳定或50e收敛。准入后先报告结果、风险和预算再等用户决定。生产准入仍需完整H600评分、AP75/90/95、尺寸定位分析与固定强池替换重放。

## 今晚建议顺序与停止条件

1. 当前rsync已退出0，下一步核对TX暂存文件的大小和SHA；匹配后再以不覆盖方式提升为canonical checkpoint路径，先做`weights_only=True`读和12类真实模型CPU strict-load。
2. 从 `runs/research/mmd-r38-round8` / RPSB 历史资产定位固定 1400/600 annotation 与场景列表；核 SHA、训练/验证交集为零。找不到则停止模型准入，不新建切分。
3. EdgeCrafter压缩包已解压。对隔离副本内的成员逐文件比对固定archive，再应用raw-loss fail-closed补丁和缺少`tabulate`时仅格式化用的本地fallback；不安装依赖。
4. 完成 CPU whole-detector 初始化审计后，再做上节 10 分钟 CUDA 级联准入。如果文件下载、标注身份、runtime 兼容或权重逐张量证明任一项失败，记录工程失败并释放 GPU；不要称为科研阴性。
5. 准入通过时，只用不超过10分钟短段记录每次batch前向/反向、step、跳步和checkpoint耗时；以有效更新的保守中位吞吐外推35,000步，并加30–50%导出、验证、I/O及变速余量。短段不是完整epoch测量，外推须带区间，不得声称已验证训练时长。

## 当前未完成项

- [x] 读取 9c3c1d0 main 与两条 ECDet 队友分支历史；确认旧正式 run 是 random initialization。
- [x] TX 实时硬件/内存/显存/磁盘只读快照，确认现有 `ltdetr` Python/Torch 栈含 sm_120，`pip check` 通过。
- [x] 按官方固定 commit 直取并解压1,018,958-byte EdgeCrafter archive，记录SHA；逐文件archive成员核验仍待跑。
- [x] 复用 R38/RPSB 固定配置定位并核验 Train1400/H600 JSON、manifest 哈希与互斥。
- [x] 官方权重由 WAP 下载；WAP 与 Mac 完整副本字节数和 SHA256 匹配冻结身份。
- [x] rsync-02（session 94111）已退出0，1文件、200,357,826 bytes传至TX暂存路径。
- [x] TX canonical权重字节数/SHA与WAP、Mac一致；已不覆盖地提升路径。
- [ ] 官方权重在TX的`weights_only=True`读及真实12类CPU strict-load/6组参数审计。
- [ ] 用真实模型/权重运行新的 12 类全新 head strict CPU load、EMA 同步及指纹。
- [ ] 5050 实际 CUDA kernel、FP16 训练、保存/恢复、H600子集 export/score/archive/handoff 总用时准入。
- [ ] 配置LR组复审及不超过600秒的CUDA训练/恢复/小子集导出评分归档准入；未启动正式50e长训。

截至2026-12-09 11:11 UTC的进度回执见[progress_latest.json](evidence/ecdet_x_20261209/progress_latest.json)和[checkpoint_identity.json](evidence/ecdet_x_20261209/checkpoint_identity.json)。CPU第1次失败是工程路径错误，不是权重或模型阴性。尚未通过项属于迁移/准入未完成，不构成ECDet-X科研阴性结论。

