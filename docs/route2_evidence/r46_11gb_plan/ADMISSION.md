# R46 11GB 准入核查

## ECDet-X

- 固定 EdgeCrafter 提交为 `d8752b75c9beaecfcdd0e5cd207bae3b6946ae23`。源码包的文件核验范围及两套官方权重的实测大小与哈希见[准入报告](RESULTS.md)。[官方模型表](https://github.com/Intellindust-AI-Lab/EdgeCrafter/blob/d8752b75c9beaecfcdd0e5cd207bae3b6946ae23/README.md)
- [EdgeCrafter 许可](https://github.com/Intellindust-AI-Lab/EdgeCrafter/blob/main/LICENSE.md) 对代码及权重限定非商业用途。[赛规整理](../../COMPETITION_REQUIREMENTS.md) 记载仅使用官方竞赛数据，并未给出可核验的外部预训练豁免。Objects365 和 COCO-only 均需确认外部预训练资格，后者只排除了额外的 Objects365 阶段。
- 官方 X 配置为 640×640。迁移时应同时核对训练及验证 Resize、collate 多尺度设置、ViT 位置编码、HybridEncoder 推理位置编码、decoder anchor 和有效掩码的空间尺寸。训练路径会按特征图生成位置编码及 anchor，推理可走固定尺寸预计算。以真实 1024 输入核对训练和推理网格，并用非正方形原图验证归一化 cxcywh 到原图坐标的回映及宽高次序。
- 同步修改模型、数据和导出为竞赛 12 类，禁用 COCO 类别映射。检查 encoder score head、四层 decoder score head、denoising embedding 以及所有剩余形状差异。只允许已审计的类别张量发生转换，记录语义匹配的行与新初始化的行，保留 padding 语义与其他检测参数，严格校验最终载入。
- 执行顺序为读取 `pip_torch.exit` 和 `venv.exit`、检查 GPU 空闲及 SM75 CUDA、检查 FP16 autocast 与模型关键算子、1024 真实 batch 1 完整更新链、batch 2、一个完整 epoch、最小恢复、H600 导出评分。记录 loss、梯度、实际 optimizer 更新、EMA 状态、GradScaler 跳步和学习率、显存峰值、吞吐。以实测决定 checkpointing 和梯度累积。全程仅 Train1400/H600。

## Co-DETR

- 官方 Swin-B 36 epoch 完整 COCO 检测权重（57.5 AP）已从 Drive 获取并校验，继续作为高优先级备选。[固定版本模型表](https://github.com/Sense-X/Co-DETR/blob/26653521e47157fdd819e764b4bb949057ea9f3b/README.md#co-deformable-detr) · [官方权重](https://drive.google.com/file/d/1uX-9_Eb38FBjyA5HCkEeBwm_TWRRMAFX/view)
- 官方验证栈为 Python 3.7.11、Torch 1.11.0、CUDA 11.3、MMCV 1.5.0，仓库自带 MMDetection 2.25.3。[OpenMMLab 索引](https://download.openmmlab.com/mmcv/dist/cu113/torch1.11.0/index.html) 有对应 Linux cp37 的 mmcv-full wheel。优先在独立环境验证预编译 Deformable Attention 的 CUDA forward/backward 和 autocast；工程成本超出预算时评估 Swin-T 或其他完整权重候选。

## 执行回执

- 初查时 AutoDL SSH 在域名解析阶段失败。后续已接管安装，保留原任务及失败回执，并完成独立环境和 ECDet-X 实测。当前状态、预算、检查点评估及 Co-DETR 进展见[准入报告](RESULTS.md)。
- 准入通过后提交实测预算及正式训练配置，另行申请长训。候选后续价值以定位互补性和强池边际增益验证。
