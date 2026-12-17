# Co-DINO Swin-L 64.1：天选 CPU 实际准入

**已入持久队列 #100，仅 10 分钟 GPU 准入。** 原控制锁下实读顺序：#96 第二视图运行，#97 IR-Bag R恢复，#98 H2-DETR，#99 QF-DETR，#100 Co-DINO，#101 GD-T12。未抢占、未租卡、未付费、未访问 H600/Test1000，尚无显存/吞吐/AP 结果。

## 来源与隔离

- Kiro [固定交接 fce7118](https://github.com/LouisLu010/multimodal-object-detection/tree/fce71186a6bb106fccdd7c41be51dd7e9d200124/research/codino_20261217)，[MMDetection v3.3.0 固定上游](https://github.com/open-mmlab/mmdetection/tree/44ebd17b145c2372c4b700bfb9cb20dbd28ab64a)。只把源码从浅 checkout 导出到独立目录，不在 MMD 根克隆、无 main 或 fusion 环境修改。
- 天选实读 RTX5050 SM 12.0、8151 MiB；Torch 2.7.1+cu128 含 sm_120，TorchVision 0.22.1+cu128 扩展标记 CUDA 12080；未找到本机 nvcc，因此没有装不匹配的 MMCV 二进制，也没有假称 native MMCV CUDA 编译通过。隔离 mmcv-lite 2.1.0、MMEngine 0.10.7，用原参考几何的分块可微 Torch MSDA + 本机 torchvision RoIAlign/NMS，CPU SoftNMS 逐步保留原排序和剔除规则。意外扩展调用明确报错。仅精度桥接，不替换辅助头。
- [官方 64.1 权重](https://download.openmmlab.com/mmdetection/v3.0/codetr/co_dino_5scale_swin_large_16e_o365tococo-614254c9.pth) 已在独立低优先级 systemd 下载服务断点落盘，946099183 B，SHA256 `614254c94b57acbff6a4448f7aa5d6315f8483b115438796e2606ce7a62712fe`。识别出原件是扁平 OrderedDict，严格加载692项。只新置20项查询分类、DN类嵌入、RoI类别头和类特异回归、ATSS类别头（旧 DN 另1项更名）。234826789 参数可训练。Swin 窗口 bias/index 与编码器、主回归均保留。

## 已实测

- MSDA 对实际 MMCV 官方 CPU reference 输出最大差4.768e−7；value/采样位置/attention 权重反传差分别为9.537e−7/0/0。ROIAlign 已测平面解析值与输入特征梯度；硬 NMS 及原规则 SoftNMS 测试通过；CPU镜像精确 AdamW 三次更新与直接 AdamW 位级一致。GPU kernel、峰值、吞吐尚未验证。
- 真实 Train1400 图49，1920×1080→1365×768（约1024²像素面积，非768²），全标注 CPU 原生 Co-DETR loss 前向通过，RPN/RoI/ATSS/DN和协同正样本辅助路径都保留。总loss 144.9013672，共82项有限 FP32。实际桥接调用 MSDA 24、硬 NMS 6、RoIAlign 3。真实全图 loss 69.08秒，服务阶段86.98秒，峰RSS约3.16GiB。包括依赖、权重容器与配置类型故障定位在内的已测CPU161.53核秒、各检查墙钟累加194.84秒，GPU0。未用 CPU 做完整反传以避免挤占主训练；完整模型梯度和实吞吐纳入已批准10分钟内。
- CUDA 仅尝试 BF16 前向＋FP32 loss，batch1累积2，原生 Swin/encoder gradient checkpointing。首选 fused AdamW；显存不足才试已验证的 CPU精确AdamW，再考虑保存张量卸到CPU，不降分辨率、不冻结。按真实样本测试两个完整更新与主干改动，输出吞吐/峰值和仅准入快照；没有自动长训或生产。总GPU硬限600秒，专用 cgroup RAM9GiB、禁swap；无GPU阶段运行时不预报可训轮数。

TX 目录 `runs/research/astra-codino-prep-20261217a/v1`。冻结清单SHA256 `227394914c2a5b4bcec03cae1e1ae942a7a0f01738e6be6fbfdd139040a49b4e`；队列规格 `23e264c7a0f8e9194dfe034280ab71ad416f2a758658fb73ab06f59ea9d52ec3`；原队列备份已落盘。固定实施及本地结果包含于本目录，不上传任何权重、标注或图片。
