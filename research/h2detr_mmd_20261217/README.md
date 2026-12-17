# H2-DETR 全检测器微调：CPU 准入与队列回执

用户授权 `Sentinel_5fa7eece7e6c81918e95e0325ec9c3f8`。实际已用原 control.lock 登记 **#97 queued**：#94 IR-Bag R 正在执行、#95 IR-Bag T、#96 第二视图、#97 H2-DETR、#98 GD-T12。队列未暂停，未修改任何运行项，未新建调度器。原队列信息在 TX 独立目录备份。队列位置可随用户下次重排变化。

## 官方来源与实际初始化

- [上游 H2-DETR](https://github.com/Intellindust-AI-Lab/H2-DETR/tree/decdc730f7b0a711d5f36fcd1bb0b4713b73b694)，[论文](https://arxiv.org/abs/2612.14489)，[官方权重发布](https://github.com/capsule2077/H2-DETR/releases/tag/v1)。VisDrone 同条件 M 比 ECDet +3.6 pp 是外部比较，不是 MMD 增益预测。
- Mac 仅 shallow source；TX 仅从固定提交 git archive 提取 configs/engine/README/LICENSE/requirements 到隔离目录，无 Git 历史、不写 main、不动现有 Python 环境、不下载训练数据。保留官方 RoPE 和原始主干、编码器、decoder、GIoU/FDR/DN。使用原生精确 SciPy 线性指派，无编译或新依赖。隔离源码只修改 matcher/criterion，从将非有限值静默变为有限改为明确终止并报告；其余运算不变。
- VisDrone M 官方权重 SHA 已和 release 的 a2a07513eed245bfccec1f78270666a8bc8e37a8c3ac2ccabde88490e1ba433b 一致。由 10→12 类仅重置 11 项分类/DN状态。重建两项输入分辨率相关状态 `decoder.anchors` 和 `decoder.valid_mask` (8400→21504)，其余 680 张量严格同形加载，动态 RoPE 原生保留。19,891,480 参数可训，仅官方固有 D-FINE 常量 up 和 reg_scale（各1参数）不训，BN 运行统计固定而仿射可训。X/L 分别接受官方80类权重；实验准入时读取完整 SHA 和对应结构，未收到、大小不对或权重不符不阻塞 M。

## 实际 CPU 准入

天选原运行环境；官方 M + 真实 Train1400 图2、6，1024² 非合成图，b1×2 梯度累积一次 AdamW。完整 native forward/matcher/DN/FDR、FP32 loss 59.6091747284，裁剪前有限梯度 516.6749268，确认主干参数更新。真实运行无 CUDA 初始化，不访问 H600/Test1000。成功 CPU 24.72核秒／墙24.91秒／RSS2943508 KiB；首闸把官方两个固有常量算进“应可训项”造成断言，修正断言非改模型，失败耗2.46核秒／墙2.58秒。累计 CPU27.18核秒、墙27.49秒、GPU0。X/L 仅为静态兼容准备，GPU显存与吞吐均未实测。

## 接续训练

- Train1400 独立训练清单与合法 RGB 原图，固定 PIL 1024²、ImageNet 归一化、确定性水平翻转；不追加外部训练集，不读 H600/Test1000。优先 b2，显存不足 b1累积2，再必要时对原 Transformer blocks 用梯度检查点；不降至768。不遮蔽 DN、非有限损失或空标注，不用等步对照消耗预算。
- 120 GPU 分钟硬限含首次短准入和最终权重。M 优先；若 X/L 权重到位，所有短准入共享最多180秒，有效试步保留到选中臂。只有投影至少8轮并维持 M 的70%曝光吞吐才允许更大的 COCO 初始化优先，否则默认 VisDrone M；没有全量对照训练。按真实步耗推算剂量并预留开销，不套用官方 COCO/VisDrone 训练轮数。M/L/X 基础主干 LR 分别1e−5 /5e−6 /2.5e−6，其他主体1e−4，分类与DN 3e−4，200次更新暖启、cosine 至20%，梯度裁剪0.1；成功步骤更新 EMA，保存完整12类 native EMA，固定出口供后续独立生产转换。
- 墙125分钟、CPU180核分钟、RAM10GiB、CUDA reserved6.9GiB、盘4GiB、无swap，自动保护且原始日志不覆写。服务按原 GPU lock 独占。EMA 完成不等于已导出或打榜，不对精度与到达时间作保证。X/L 只有权重同步且实际准入合格才可能替换 M。官方 COCO M / VisDrone S 只保留、未进首轮筛查。

冻结队列 SHA256 `335582780704547bbd38167c22d9bcdb07b8620934337e0cdf99b23cd4998994`，清单 `b15b56971d31a6d2c192cb59d5203c79cb937e177744f877eff93d845ce22ccc`，隔离上游文件清单 `ed82f25517442476d99467312672894c3210899d5b258d6ff9909d5813aefadc`。文件里的训练队列位置是当时真实读回。GitHub 独立分支无训练权重、图像和标注，无 main 修改。
