# R45 LightlyTrain LT-DETR 官方源码核查

核查时间：2026-12-04。范围限于 Lightly 官方 `v0.17.0` 源码包、`v0.18.0` 源码 tag/官方文档与权重注册；未安装包、未下载模型权重、未运行 GPU。0.17 源码包由官方 GitHub `v0.17.0` tag archive 取得；0.18 checkout 为 commit `0d0ec65bea3ef952ae51f93440d9986333dc5b79`。因此以下是源码/配置事实，不是天选显存准入或训练性能结果。

## 决策结论

旧 LT-DETR ConvNeXt Small、Base、Large 均有官方完整 COCO 检测器 checkpoint，且 0.17 与 0.18 均保留注册项。适合以其完整检测器作为初始化开展 Train1400 迁移。权重不是只含 backbone 的 DINOv3 文件：别名指向 Lightly 导出的 LT-DETR COCO checkpoint；用别名可通过注册 SHA 校验后加载。

这组模型默认是 ConvNeXt 多尺度 CNN + HybridEncoder + RT-DETRv2 decoder。它以 300 个 query 做集合预测，并用 Hungarian 一对一匹配、Varifocal 分类与 L1/GIoU 框损失；核心匹配和训练目标与 YOLO 稠密分配/抑制式检测器有实质差异。其 ConvNeXt 图像表征也与 ViT、HGNetv2 路线不同。Lightly 文档报告的 COCO 验证成绩仅为 640 输入参考值，不能外推到 MMD、1024 输入或融合收益。

## 模型别名与完整权重身份

`config.py` 将三个 `*-ltdetr-coco` 名称注册为可下载 `ModelAlias`，并绑定权重文件名和 SHA-256；同一个架构也有不带 `-coco` 的架构名。迁移应从完整 COCO alias 开始，不能误用 `*-notpretrained-ltdetr` 或只加载 backbone 权重。

| 规格 | 完整检测器别名 | 官方权重文件 | 注册 SHA-256 | 官方 COCO AP / 参数量（640） |
|---|---|---|---|---:|
| Small | `dinov3/convnext-small-ltdetr-coco` | `dinov3_convnext_small_ltdetr_coco_251218_8f7109ab.pt` | `8f7109ab406aa92791e4e4ca6249ab9a863734795676c81b91dbd4cc4b1ef387` | 56.9 / 82.7M |
| Base | `dinov3/convnext-base-ltdetr-coco` | `dinov3_convnext_base_ltdetr_coco_251218_836adb6b.pt` | `836adb6b5122665a24b6da3ee1720b9f3d0fc3c30cee44cfbd98dcb79fe0809a` | 58.6 / 121.0M |
| Large | `dinov3/convnext-large-ltdetr-coco` | `dinov3_convnext_large_ltdetr_coco_251218_03fe6750.pt` | `03fe6750392daf3ecd32bbab3f144bd5c4d6cdc8bd75635f9e1c5e296e7dd8b0` | 60.0 / 230.0M |

参数量/AP 是 Lightly 官方表格中的 COCO 640 结果，不是显存估计或本项目表现。Small、Base、Large 的完整检测器 checkpoint 不是同一模型改名：各自按 ConvNeXt 特征通道配置 HybridEncoder 和同一类 RT-DETRv2 decoder。

源码与官方文档：[0.17 object detection docs](https://docs.lightly.ai/train/0.17.0/object_detection.html)、[0.18 object detection docs](https://docs.lightly.ai/train/0.18.0/object_detection.html)、[0.18 registry source](https://github.com/lightly-ai/lightly-train/blob/v0.18.0/src/lightly_train/_task_models/ltdetr_object_detection/config.py#L57-L72)、[0.18 aliases](https://github.com/lightly-ai/lightly-train/blob/v0.18.0/src/lightly_train/_task_models/ltdetr_object_detection/config.py#L834-L900)。同一权重注册也存在于 0.17 的 `config.py`。

## 架构、匹配与损失

- ConvNeXt Tiny/Small/Base/Large 输出三层步幅 8/16/32 特征；Small/Base/Large backbone 特征通道分别为 `[192,384,768]`、`[256,512,1024]`、`[384,768,1536]`。三层进入 HybridEncoder，再投影至 decoder 的 384 通道。
- COCO aliases 版本为 `v1`，默认 decoder 是 RT-DETRv2，默认 6 层、300 queries、100 denoising queries，deformable multi-scale attention。0.18 支持显式指定 D-FINE decoder，但给定 COCO checkpoint 的架构/decoder身份应保持一致；本轮没有证据支持把完整 RT-DETRv2 COCO 权重直接当作 D-FINE 初始化。
- 官方 matcher 是 HungarianMatcher；matcher cost 默认为分类 2、L1 框 5、GIoU 2，并使用 focal 形式分类 cost。RT-DETRv2 criterion 默认 Varifocal loss 权重 1、L1 框权重 5、GIoU 权重 2。与按 anchors/点进行稠密正负分配的 YOLO 体系不同，它对 query 与 GT 做一对一匹配。来源：[matcher and criterion config](https://github.com/lightly-ai/lightly-train/blob/v0.18.0/src/lightly_train/_task_models/ltdetr_object_detection/train_model.py#L150-L164)、[RT-DETRv2 decoder config](https://github.com/lightly-ai/lightly-train/blob/v0.18.0/src/lightly_train/_task_models/ltdetr_object_detection/config.py#L286-L320)。

## 12 类迁移与头部语义

正确构建路径是用完整 `*-ltdetr-coco` alias、当前数据 `names` 的 0–11 类映射调用官方 object-detection train API。模型构建器从 `len(data.included_classes)` 建 12 类 decoder 和 criterion；类别 ID 在模型内部映射到连续索引，postprocessor 再映回数据配置里的 ID。

RT-DETRv2 在 `load_state_dict` 注册了类别数兼容钩子，COCO 的 80 类 score heads 可在载入到 12 类模型时调整形状，denoising class embedding 也单独处理。官方默认策略在 80→12 时**截取 checkpoint 的前 12 个类别行**；它不读取标签名称，因此不会语义匹配 MMD 与 COCO 类别。若这 12 个数据类不与 COCO 前 12 行一一对应，应像 R45 主实现当前采用的方案那样，显式将 `enc_score_head`、全部 `dec_score_head` 和 `denoising_class_embed` 初始化为 12 类新头，只对这些已知分类张量跳过预训练值，其余模型键要求完整匹配并逐项核对未改变。此做法保留完整检测器除分类语义外的初始化。不要使用 `strict=False` 静默忽略整批不匹配键。

来源：[decoder constructs class heads and registers hooks](https://github.com/lightly-ai/lightly-train/blob/v0.18.0/src/lightly_train/_task_models/object_detection_components/rtdetrv2_decoder.py#L404-L534)、[class-count adaptation hooks](https://github.com/lightly-ai/lightly-train/blob/v0.18.0/src/lightly_train/_task_models/object_detection_components/hooks.py#L75-L200)、[12-class model construction](https://github.com/lightly-ai/lightly-train/blob/v0.18.0/src/lightly_train/_task_models/ltdetr_object_detection/task_model.py#L258-L293)。0.17 同样包含 RT-DETRv2 的头部兼容 hook。

## 分辨率、增强与位置约束

官方 object-detection 默认输入为 640×640；LT-DETR 默认尺度抖动选择 480–800（包括 640），不能原样作为 R45 正式配方。需显式将验证/部署 `image_size` 定为 1024×1024，并把训练尺度抖动候选限制到 1024 或以上；1024/1056/1088 等 32 的倍数是适合 ConvNeXt 步幅 32 的直接候选。检查 mosaic 输出尺寸等增强子配置，让最终送入网络的训练张量满足本轮分辨率要求，而非仅把验证尺寸设成 1024。

ConvNeXt 没有固定 ViT patch positional embedding 网格限制；其 feature pyramid 采用 8/16/32 步幅。RT-DETRv2 将 `eval_spatial_size` 与模型 `image_size` 绑定以生成部署 anchors，训练和原生导出应使用同一输入/预处理合同。官方 scale-jitter 的 `divisible_by=auto` 特别根据 ViT patch size 约束；ConvNeXt 的 `patch_size` 为 None，代码不自动将其约束到 32，因此建议配方自行明确尺寸集合。

LT-DETR 原生训练增强含 photometric distort、zoom-out、IoU crop、horizontal flip、scale jitter、mosaic、mixup、copy-blend，并用总 step 自动解析若干增强的开启/关闭阶段；应按 Train1400 的实际 loader batches、microbatch 和 gradient accumulation 重新解析 schedule。来源：[train transform defaults and sizes](https://github.com/lightly-ai/lightly-train/blob/v0.18.0/src/lightly_train/_task_models/ltdetr_object_detection/transforms.py#L46-L110)、[scale jitter and mosaic/mixup/copyblend args](https://github.com/lightly-ai/lightly-train/blob/v0.18.0/src/lightly_train/_task_models/ltdetr_object_detection/transforms.py#L180-L250)、[resolution resolution and ConvNeXt handling](https://github.com/lightly-ai/lightly-train/blob/v0.18.0/src/lightly_train/_task_models/ltdetr_object_detection/transforms.py#L252-L320)。

## 训练时钟、显存措施、导出

- Python ≥3.8 且 <3.14；runtime 声明 `torch>=2.1.0`、`torchvision>=0.16.0` 和 PyTorch Lightning/Fabric、torchmetrics detection、Albumentations、pycocotools 等依赖。项目发布元数据没有将 2.7.1+cu128 排除，但这不是 Windows RTX5050/CUDA128 的运行验证。独立环境应固定彼此匹配的 Torch/TorchVision CUDA wheel，不需要为了 LT-DETR 覆盖已有环境。源码：[0.18 pyproject](https://github.com/lightly-ai/lightly-train/blob/v0.18.0/pyproject.toml#L20-L55)。
- `gradient_accumulation_steps` 是正式训练配置项，有效 batch=`batch_size × accumulation_steps`，优化器更新频率按 accumulation 边界计算。训练 step 不是 epoch；官方默认 266,112 steps 是按 COCO 规模声明的默认 schedule，不能直接套给 Train1400。按目标 epoch、当前 DataLoader microbatches 及有效 batch 重新设定 `steps` 和 FlatCosine 增强尾段。
- 混合精度由 `precision`（API 默认 `bf16-mixed`）配置；是否适合目标 GPU 要以准入实测为准。LTDETR detection 默认启用 EMA，decay 0.9999、warmup 2000 steps。优化器为 AdamW，基础 `lr=5e-4` 随全局 batch 按平方根缩放，ConvNeXt backbone 默认取基础学习率的 0.05，detector/encoder/decoder 用基础学习率；weight decay 默认 1e-4、梯度裁剪 0.1、scheduler 默认 flat-cosine。
- `backbone_freeze=True` 官方支持，但会使 backbone 不更新；分阶段解冻是外部训练控制，不是内置默认策略。官方 0.18 新增的 activation checkpointing 文案对应 DINOv2/DINOv3 ViT 等 backbone 的**pretraining**，LT-DETR ConvNeXt fine-tuning 没有官方 activation-checkpoint API。R45 自己的 ConvNeXt block checkpoint 属于需单独准入核验的工程扩展。activation checkpoint 只省激活显存、不省 optimizer state；冻结也会改变训练目标，均应实测吞吐和质量代价。
- 直接读取 `model.predict()` 不适合原生候选：postprocessor 默认阈值 0.6，且先对 `300 queries × 类别数` 展平分数、仅返回 top 300 query/class，再应用阈值。原生候选应走 `preprocess_image` + `preprocess_batch` 后调用 raw `model(images)`（输出 `logits` 与归一化 `cxcywh boxes`，形状分别为 `[B,300,C]` / `[B,300,4]`），导出 300 个 query 框及其每类 sigmoid 分数，交由统一 scorer 再筛选。对 12 类，可表示至多 3,600 个 query/class 候选假设，但独立定位框仍只有 300 个 query。来源：[raw forward](https://github.com/lightly-ai/lightly-train/blob/v0.18.0/src/lightly_train/_task_models/ltdetr_object_detection/task_model.py#L370-L402)、[default top-k and threshold](https://github.com/lightly-ai/lightly-train/blob/v0.18.0/src/lightly_train/_pre_post_processing/object_detection.py#L135-L170)。

## 许可与风险

- LightlyTrain 源码采用 AGPL-3.0。官方 v0.18 licensing 文档进一步说明，AGPL 下用该框架训练产生的权重也受 AGPL 约束；非商业社区许可是可申请的另一条路径，商业使用则需 commercial license。私有竞赛源码/权重的提交或对评测方交付，需先与竞赛提交条款和采用的 Lightly 许可路径核对，不能假设框架免费使用就等于模型可按任意方式闭源分发。
- 该检测器的 DINOv3 backbone 来源也受 Meta 自定义 DINOv3 license 约束。其许可允许使用、复制、修改与派生，但分发 DINO Materials 或衍生品时要求随附许可；含有 DINOv3/Lightly 预训练材料的模型权重需保留相关许可信息。MMD 比赛评测/公开提交是否构成该许可下的 distribution，以及竞赛条款是否兼容，当前没有法律解释，列为发布前核对项。
- 许可依据：[Lightly 0.18 licensing](https://docs.lightly.ai/train/0.18.0/licensing.html)、[official licensing source including trained weights](https://github.com/lightly-ai/lightly-train/blob/v0.18.0/docs/source/licensing.md)、[DINOv3 license included in official distribution](https://github.com/lightly-ai/lightly-train/blob/v0.18.0/licences/DINOv3_LICENSE.md)、[official component notice](https://github.com/lightly-ai/lightly-train/blob/v0.18.0/NOTICE)。

## 工程准入边界

官方源码已证明规格、可下载权重和训练接口存在；并未证明 8GB 能装下 Large、Base 或 Small 的 1024 前反向、EMA 与 optimizer state，也未提供该设备上的吞吐、温度或稳定性数据。规格选择仍必须按 R45 Windows 准入测出真实峰值显存与 step time 后决定。官方默认 ConvNeXt 无 activation checkpoint；若 R45 扩展通过逐 block non-reentrant checkpoint，保留 RNG，并校验梯度/损失及更新与不检查点路径的等价性，再以实测时间收益决定是否用于正式训练。
