# R46 11GB 准入核查

## ECDet-X

- 交接记载源码为 EdgeCrafter `d8752b7`，本地源码包无 Git 元数据。正式复现前应以固定提交重新核验来源和内容。官方 README 发布了 [COCO-only](https://github.com/capsule2077/edgecrafter/releases/download/edgecrafterv1/ecdet_x.pth) 和 [Objects365→COCO](https://github.com/capsule2077/edgecrafter/releases/download/edgecrafterv1_o365/ecdet_x_o3652coco.pth) 权重。后者本地和服务器文件一致性见交接报告。COCO-only 下载探测因 GitHub 域名解析失败而未完成。
- [EdgeCrafter 许可](https://github.com/Intellindust-AI-Lab/EdgeCrafter/blob/main/LICENSE.md) 对代码及权重限定非商业用途。[赛规整理](../../COMPETITION_REQUIREMENTS.md) 记载仅使用官方竞赛数据，并未给出可核验的外部预训练豁免。Objects365 和 COCO-only 均需确认外部预训练资格，后者只排除了额外的 Objects365 阶段。
- 官方 X 配置为 640×640。迁移时应同时核对训练及验证 Resize、collate 多尺度设置、ViT 位置编码、HybridEncoder 推理位置编码、decoder anchor 和有效掩码的空间尺寸。训练路径会按特征图生成位置编码及 anchor，推理可走固定尺寸预计算。以真实 1024 输入核对训练和推理网格，并用非正方形原图验证归一化 cxcywh 到原图坐标的回映及宽高次序。
- 同步修改模型、数据和导出为竞赛 12 类，禁用 COCO 类别映射。检查 encoder score head、四层 decoder score head、denoising embedding 以及所有剩余形状差异。只允许已审计的类别张量发生转换，记录语义匹配的行与新初始化的行，保留 padding 语义与其他检测参数，严格校验最终载入。
- 执行顺序为读取 `pip_torch.exit` 和 `venv.exit`、检查 GPU 空闲及 SM75 CUDA、检查 FP16 autocast 与模型关键算子、1024 真实 batch 1 完整更新链、batch 2、一个完整 epoch、最小恢复、H600 导出评分。记录 loss、梯度、实际 optimizer 更新、EMA 状态、GradScaler 跳步和学习率、显存峰值、吞吐。以实测决定 checkpointing 和梯度累积。全程仅 Train1400/H600。

## Co-DETR

- [官方表](https://github.com/Sense-X/Co-DETR#co-deformable-detr) 列出 Swin-B 36 epoch 完整 COCO 检测权重（57.5 AP）；优先官方 Drive 内 3x 文件。尚未下载或计算哈希。
- 官方验证栈为 Python 3.7.11、Torch 1.11.0、CUDA 11.3、MMCV 1.5.0，仓库自带 MMDetection 2.25.3。[OpenMMLab 索引](https://download.openmmlab.com/mmcv/dist/cu113/torch1.11.0/index.html) 有对应 Linux cp37 的 mmcv-full wheel。优先在独立环境验证预编译 Deformable Attention 的 CUDA forward/backward 和 autocast；工程成本超出预算时评估 Swin-T 或其他完整权重候选。

## 执行回执

- AutoDL SSH 在域名解析阶段失败，未登录。当前 pip 退出码、GPU 占用、全部实测准入与资源预算待验证。未启动训练，也未操作已有安装任务。
- 准入通过后提交实测预算及正式训练配置，另行申请长训。候选后续价值以定位互补性和强池边际增益验证。
