
# ECDet-X 迁移与准入报告

日期：2026-12-09。研究基线为 `origin/main` `9c3c1d06c3be3bbb4aa4711f2e958e929fdbb2f5`。队友来源为 `origin/route2-teammate` `c52cf8d363d4c633c08af74a107ec5ed699af1fd` 与 `origin/work/route2-r46-11gb-admission` `62481357a6e738641a34318c07622c1d9ad47e57`。

## 当前结论

ECDet-X 仍值得作为最后一个新架构亲本尝试，但现有 R46 的 50 轮结果不是预训练 ECDet-X 的能力上限：那次训练从随机初始化开始，H600 mAP50–95 为 24.91%。R46 对官方权重只做过 CPU 结构审计，没有把它加载进正式训练器。

本轮已在天选确认可运行 Blackwell 的既有 Python 环境，并从固定官方 pin 取回、解压 EdgeCrafter 源码。官方权重已由现有 WAP VPS 下载，WAP 与 Mac 副本均核对为 200,357,826 bytes、SHA256 `be9c77cd4def8aadd0cc679944ba57412f363de2d44f7c6b900289e61316314c`。同一条 Mac→TX rsync 仍在传输：最近只读快照见 TX 隐藏 partial 129,499,136 bytes、远端 rsync 服务端仍运行，未见完成码；不启动第二份传输。直到 TX 最终文件字节数和 SHA 核验通过，不能把权重转运记作完成。真实模型 CPU strict-load 与 GPU 准入尚未启动。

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

该版本选择有官方硬件依据：NVIDIA 将 GeForce RTX 5050 列为 CC 12.0；PyTorch 预编译 Blackwell 支持从 2.7/cu128 开始。[NVIDIA Compute Capability 表](https://developer.nvidia.com/cuda/gpus) · [PyTorch 2.7 发布说明](https://pytorch.org/blog/pytorch-2-7/)。R46 使用的 2.6/cu124 只在 SM75 上做过验证，不能移到 RTX 5050。本轮还没有调用 CUDA 建立实际算子回执；`arch_list` 是构建信息，不是 GPU runtime 准入。

训练/验证切分已从队友 RPSB 的 R38 固定配置定位并只读核验：`runs/ops/r38-c3/train/effective_config.yml` 映射到 `runs/data/mmd-r11-coco/train.json`（SHA256 `c5447da8e96a149a91bf7fd6007258b99fa7ba01e26193ce26f785dd50b1c694`，1400 张）与 `val.json`（SHA256 `0c57974a0a4e56f102a8da8deffcb10e99875bccddc73449291139133ade304d`，600 张），类别ID 0–11 与 MMD 顺序相同。RPSB H600 manifest `.e02-split/multimodal_val_30.txt` SHA256 为 `eff91a912bd953f812860ab6747b2c83f575b08ac9cb68e9f9a83ef32db771aa`，600 个名字与 val 注释完全一致；Train1400 与 val/H600 文件名交集均为零，图像路径和合同文件都存在。不得重建随机划分。查找范围没有读取 Test1000 图像或预测。

## 12 类迁移实现

[迁移核心](../research/ecdet_x/pretrained_init.py)采用 whole-detector checkpoint 初始化，分类头全新初始化，避免把不完整或跨域 COCO 类别映射当成严格同义。12 个 MMD 类别为 `person, boat, animal, seat, sign, bicycle, car, ball, light, garbage can, uav, tricycle`；11 个 encoder/decoder 分类及 denoising 张量均由当前 12 类模型初始化，包括 13 行 denoising embedding 的 no-object 行。

加载器只允许两组例外：上述 11 个类别张量；以及 `decoder.anchors`、`decoder.valid_mask` 两个由目标架构按 1024 网格生成的 buffer。R46 已审计 640 的形状为 `[1,8400,4]` / `[1,8400,1]`，1024 应为 `[1,21504,4]` / `[1,21504,1]`。其余 762 个张量要求 source/target 名称、形状、dtype 一致并逐张量核对加载相等；先以 `strict=True` 加载包含目标初始化值的完整 state dict，再检查所有遗漏和未解释差异均为零。helper 也要求官方文件精确字节数和 SHA。

必须在模型完成 checkpoint 载入后，把 EMA 从 student 完整同步并将 `updates` 置零；对 student/EMA 做逐张量相等检查及全状态指纹。optimizer、scheduler、GradScaler 都用新状态；禁止恢复之前随机初始化的 R46 checkpoint。checkpoint / `run.json` /最终归档都保留 source SHA、初始化模式、加载/跳过张量清单、类别数、输入尺寸、EMA 初值指纹和配置哈希。这样才能证明正式训练真正用了预训练。

## GPU 准入合同

所有阶段使用既有 ltdetr 环境、固定 1024 RGB、FP16 AMP、Train1400/H600，日志和 `exit_code.txt` 分开持久化到唯一新目录。每个阶段用有界 launcher/systemd 运行；先确认当前 GPU 无计算进程、MemAvailable/PSI/Swap 快照健康，且有不超过 10 分钟的总 GPU 预算。不得加载 Test1000、启动长训或覆盖已有产物。

1. **CUDA/算子**：验证 5050 CUDA context、FP16 矩阵算子、EdgeCrafter 所需注意力与采样算子的前向/反向。记录 torch/CUDA/driver/compute capability、`arch_list` 和真实出错信息。任何 `no kernel image`、缺模块或自定义 op 编译要求都作为工程阻塞单列；不临时安装依赖。
2. **真实权重 CPU 迁移**：加载官方权重和固定 source，核 SHA、source key/shape、1024 位置网格/anchor、全新12类头；CPU strict-load、762 个非头张量逐张量相等、11 个头与两个 1024 buffer 保留目标初始化状态。保存可读完整 receipt。不得把只验证存在 checkpoint 的审计当作训练加载。
3. **真实训练小段与恢复**：实际 1024 数据最多24 batch，要求至少2次有效 optimizer 更新、有限 loss/梯度、参数变化、EMA更新；在 step 边界原子保存完整状态，恢复后核对 model/EMA/optimizer/scaler/step 状态一致，再完成一次有效更新。预算以真实记录累计，不超过 GPU 总上限。任何 batch2 OOM 只可开新 attempt 尝试模型原生 activation checkpointing 与 batch1/累积；分辨率保持 1024。
4. **推理/计分/归档**：用同一初始化模型至少对真实 H600 小子集执行导出，复用比赛坐标/类别输出格式和现有评分器入口，验证 CPU score、manifest、SHA、archive 和 next-stage handoff。若完整 600 图导出可能超总 GPU 上限，限定小子集并明确这是工程合同回执，不冒称正式 H600 性能评分；CPU 的完整 600 评分只有拿到固定 annotation 和候选资产后才另行计量。

准入结果仅回答工程与初始化真实性，不是模型收益证据。通过后再以固定母体和新优化器准备 20–30 epoch 正式计划，按准入实测吞吐给出预算；先向用户报告后等待今晚长训决策。正式结果应完成完整 H600 导出、统一 AP50–95/AP75/90/95、尺寸定位分析与固定强池替换重放。没有这些结果不进入亲本池。

## 今晚建议顺序与停止条件

1. 先确认 TX 的下载命令已经退出、查看各阶段 exit/stdout/stderr 与实际文件，再按现有来源续传；检查新目录、完整 SHA 和 weight-only CPU 读取。任何文件已完整且 SHA 匹配时直接复用。
2. 从 `runs/research/mmd-r38-round8` / RPSB 历史资产定位固定 1400/600 annotation 与场景列表；核 SHA、训练/验证交集为零。找不到则停止模型准入，不新建切分。
3. 对压缩包解到隔离 run 子目录，按 fixed commit 对比关键训练、模型和几何文件；审计 existing environment 缺包究竟是否由训练/导出入口实际 import。入口确实依赖未安装模块时停止并报告，不能自行 pip/conda install。
4. 完成 CPU whole-detector 初始化审计后，再做上节 10 分钟 CUDA 级联准入。如果文件下载、标注身份、runtime 兼容或权重逐张量证明任一项失败，记录工程失败并释放 GPU；不要称为科研阴性。
5. 准入通过时，正式训练上限暂按旧 11GB 实测作粗略参照：50 epoch 在 2080 Ti 共约 4.4h（准入计划曾保留7h）；5050 8GB 的实际耗时尚不可估。用 2–3 个完整 epoch 的真实吞吐乘正式 epoch 数，再额外预留 30–50% 导出、I/O 和变速余量，形成用户可审核预算。正式训练配置/epoch 数不在本准入中预先锁定。

## 当前未完成项

- [x] 读取 9c3c1d0 main 与两条 ECDet 队友分支历史；确认旧正式 run 是 random initialization。
- [x] TX 实时硬件/内存/显存/磁盘只读快照，确认现有 `ltdetr` Python/Torch 栈含 sm_120，`pip check` 通过。
- [x] 按官方固定 commit 直取 1,018,958-byte EdgeCrafter source archive，并记录文件 SHA。
- [x] 复用 R38/RPSB 固定配置定位并核验 Train1400/H600 JSON、manifest 哈希与互斥。
- [x] 官方权重由 WAP 下载；WAP 与 Mac 完整副本字节数和 SHA256 匹配冻结身份。
- [ ] 当前 rsync-02（session 94111）转运至 TX。最近远端隐藏 partial 129,499,136 bytes，rsync 服务端进程仍运行，completion/exit 回执尚未产生。
- [ ] TX 最终权重字节数/SHA、`weights_only=True` 检查。
- [ ] 用真实模型/权重运行新的 12 类全新 head strict CPU load、EMA 同步及指纹。
- [ ] 5050 实际 CUDA kernel、FP16 训练、保存/恢复、H600子集 export/score/archive/handoff 总用时准入。
- [ ] 准入后提交 20–30 epoch 方案及 5050 实测预算供今晚决策；本轮没有启动正式长训。

截至 2026-12-09 10:08 UTC 的进度回执见 [progress_latest.json](evidence/ecdet_x_20261209/progress_latest.json)。尚未通过项仍属于迁移/准入未完成，不构成 ECDet-X 的科研阴性结论。

