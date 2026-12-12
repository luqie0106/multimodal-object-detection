# ECDet BN 协议修正与工程储备｜2026-12-12 北京时间

本次基于 `origin/main@72e91ff3d1758b283a27996c1879f87f25768cfe` 的 AGENTS，以及 [Kiro 第八轮](https://github.com/LouisLu010/multimodal-object-detection/blob/1a21a25/research/kiro/reports/20261212-round8-ltdetr-full-ecdet-batch-bn.md) §3。训练与导出证据来自实际 Train1400 Final50 和 Train2000 Full50，不以 Kiro 所读上游 main 当作锁定版本。源代码锁定 EdgeCrafter d8752b75；现有正式训练器、生产和队列均未改。

- **S0：可保留的零训练诊断，不代表已批准。** 物理 batch2 的 BN 推理敏感性、eval-only 参考统计不匹配、训练增强下偏移分别报告；不尝试把梯度累积当真正大批 BN，不以单一 AP 或 d_mean 值批准训练。运行命令、探针和停手条件见 [S0.md](S0.md)。
- **S1：不启动、不建训练执行入口。** 每轮重估统计再 FrozenBN 是改变统计来源和反向规则的训练配方，并且 EMA buffer 会跨轮平均，不等价于大物理 batch。具体条件重开设计见 [S1.md](S1.md)。
- **Projector：确证历史组率 2.5e-6、官方 X 配置 5e-4、MMD 主体 5e-5。** 这不是已证明的缺陷，保持现有亲本，不另投训练。见 [PROJECTOR.md](PROJECTOR.md)。

历史现机回执（不是新实测）：Train1400 Final50 共 35,000 次 optimizer/EMA 调用、其中 1 次 LR 为零，20,869.36 s（5.80 h）；Full50 50,000 次，19,941.01 s（5.54 h）。Train1400 Final50 现有统一 NMS70/Top100 H600 56.651796%，历史 b1 导出前向与原生后处理用 33.66 s/600 图（不含统一评分）；分辨率研究在 1152² b1 测得 650 MiB reserved，1280² b1 730 MiB；原生 1024 b2 **训练**准入曾达约 4.84–4.96 GiB reserved，不是 b8 推理的线性预测。所有新 S0 路径的实际显存、耗时和真实 H600 复现都等获准后以有界探针测量；当前不承诺资源或涨幅。Full/SAM 资源优先，不租卡。

## 验收边界

- Mac CPU 独立复跑：基础合成数据上的 BN 模式隔离、异常恢复、不同大小批的 pooled variance、配对、守卫、native adapter/NMS/e05 稳定排序。只在已存在的 CPU torch 环境运行，不访问比赛图片、模型参数或 GPU。固定 YAML 的调度器/训练循环/EMA 源码和实训回执是静态审阅，不是新训练结果。
- 已部署 Linux 的 PyTorch 2.7.1+cu128 与 Mac CPU 2.1.2 不是同一环境；后者不能直接导入整套 native engine，不能对原始 checkpoint、BF16 GPU 路径、H600 真正精度和新路径吞吐做运行保证。绝不把合成测试通过写成运行放行。
- S0 另获授权后，且 C4/Full/SAM 队列不再需要卡，才用现有共享 GPU 锁运行有界探针。无非有限输出、峰值 reserved 在 6 GiB 内且时间预算可达，才能考虑完整 S0；完整跑的历史评估基线未在 0.10 个百分点内重现就停止，优先检查评分与数值语义。任何正/负 S0 结果都不会自动启动 S1 或 Projector 臂。
