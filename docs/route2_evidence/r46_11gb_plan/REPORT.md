# 11GB 服务器研究方案修订：进展与待审核事项

2026-12-08。状态：**已暂停，等队长审核**。未训练、未占用 GPU、未改动任何已有运行。

## 1. 来源与授权（请队长核实）
- 本轮起点是用户转述的"RTX 2080 Ti 11GB 修订方案"：优先官方 Co-Deformable-DETR Swin-Base 完整检测权重；1024、FP16 AMP、activation checkpointing；先 batch 1 准入再 batch 2，必要时梯度累积；先查 Turing SM75 无原生 BF16 以及 PyTorch/MMCV/Deformable Attention 算子兼容；备选 Co-DETR Swin-T、InternImage-T/S/B Cascade、EVA-02-B Cascade、EdgeCrafter ECDet-L/X；训练预算以实测为准；Train1400/H600，不碰 Test1000。
- 我无法在会话里确认该方案是否已获队长认可，也不确定它是否落在"强亲本高分辨率"的授权范围内。队长此前的决定包括"不再追加弱亲本训练"。**请队长明确：这条线是否继续。**

## 2. 已确认的事实
**服务器（只读检查）**：RTX 2080 Ti 11264 MiB，SM 7.5，驱动 535.98，空闲；`torch.cuda.is_bf16_supported()` 为 False，只能用 FP16 AMP；`/usr/local/cuda-12.1/bin/nvcc` 存在但不在 PATH；gcc 11.4；未装 ninja；现有 D-FINE venv 为 torch 2.1.2+cu121，无 mmcv/mmdet/mmengine/timm；`/root/autodl-tmp` 剩约 40 GB。服务器可访问 pypi、hf-mirror、清华镜像，不能访问 GitHub 和 HuggingFace 原站，权重须经本机中转。

**官方权重（来自官方 README / Google Drive 目录列表）**
- Co-Deformable-DETR Swin-B：36 轮 57.5 AP、12 轮 55.5 AP，Drive 目录中有 `co_deformable_detr_swin_base_{1x,3x}_coco.pth`。**未下载**，大小和哈希未核对。官方栈为 MMDetection 2.25.3 + MMCV 1.5.0，与服务器 torch 2.1.2 的算子编译兼容性**没有证据**，未测。
- EdgeCrafter ECDet-L/X：官方有 COCO-only 与 O365→COCO 两种权重（X：57.9 / 59.9 AP，49M 参数，640 输入）。官方只给 640 结果，1024 的位置编码处理未核实。
- InternImage：官方发布的 T/S/B 检测权重为 Mask R-CNN，Cascade 只看到 L/XL；"T/S/B Cascade"未找到官方完整检测权重。EVA-02-B Cascade 未查。

**已落地的文件**
- `ecdet_x_o3652coco.pth`：200357826 字节，SHA256 `be9c77cd4def8aadd0cc679944ba57412f363de2d44f7c6b900289e61316314c`，本机与服务器一致（官方未公布哈希，此值仅作后续基准）。检查点为仅含 `model` 键的字典，775 个张量；`enc_score_head` 为 80 类、`denoising_class_embed` 81 行，换成 12 类时需重置分类头。
- 服务器 `/root/autodl-tmp/r46/`：权重、EdgeCrafter 代码（官方仓库 HEAD d8752b7，不含 .git）、独立 `venv_ec`。

## 3. 我自己做的取舍（未事先请示）
用户方案把 Co-DETR Swin-B 放第一位，我先下载了 ECDet-X 并开始建环境，理由是其依赖更轻、更接近现有 DEIM/D-FINE 流水线。这是我的判断，不是被指定的顺序。

## 4. 进行中 / 未完成
- `venv_ec`（torch 2.6.0，EdgeCrafter 要求 torch>=2.6）的 pip 安装仍在服务器后台运行，下载约 0.6 MB/s，估计还需 40–50 分钟；完成前不会产生退出码文件。仅占网络和磁盘，不占 GPU。如队长不同意此线，可停止并删除 `/root/autodl-tmp/r46/venv_ec`。
- 未做：torch 2.6 在 SM75 上的 CUDA/FP16 验证；ECDet-X 的 1024 FP16 batch 1→2 显存/吞吐实测；Co-DETR Swin-B 的权重下载、旧栈环境、算子编译；训练预算（不沿用 24GB 服务器的估计）。

## 5. 请队长审核的问题
1. 这条 11GB 线是否继续？若继续，优先 ECDet-X（低风险）还是 Co-DETR Swin-B（潜力大、依赖旧栈、可能编不过）？
2. ECDet-X 若产出强亲本，是否接入主线 R45/V35–V38 的融合？该融合属于主线，由队长决定。
3. 如批准，下一步仅为只读验证与 batch 1/2 实测（不跑正式训练），预计 1–1.5 小时加上环境安装剩余时间。

## 6. 仓库状态
本地已将 `origin/main`（至 546f3b7）合并进 `route2-teammate`（合并提交 62212f9）。仅 `train_bt.py` 冲突，按此前决定保留自己的版本，未合并队长的 R8 恢复代码。权重、检查点、venv 均在 Git 之外。
