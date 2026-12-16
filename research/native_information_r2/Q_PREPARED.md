# Q 实现锁定｜等待已批前序实际完成

按负责人批准的 [24f5417 §§0/1/4](https://github.com/luqie0106/multimodal-object-detection/blob/24f54176b443f80ad46859d017946436760762eb/research/native_information_r2/PROTOCOL.md)只准备 Q（F₀/Q/Q−）。无新层、缩放、模型、训练、H600 或 Test1000。未依赖任何主仓或生产改动。

天选运行源实际 HEAD 2083d5b92b1c7edcd2a7e19880832fbc9caa95e1 为带训练守卫的历史 checkout；实际 `decoder.py` SHA 78e196166407f6cd5086913291d8c7533c420a6eae1252bf038ef6fa1b170eef，`utils.py` SHA aaffe0ef73e9f335b77b6d5ccf3d5f06975b657551563de39dc9cfb797168929，逐字节对应官方 d8752b7。A700 `fa/final.pth`、BF16 Reader、配置与原 B700 三流均按固定历史回执验证，GPU 前确认权重哈希与 EMA 17,500 更新。GPU 只读 B 图像清单（无标注），保留原 B 图序；首 8 图核基线、共前缀拆解与实际旧原生候选，首 32 计预算、不重导。复用已有三族基线及数值评分器。

- 作用点唯一：层 1 原生 self-attention 后的 `norm1` 输出加位置向量，随后真实 `MSDeformableAttention.forward`。原 `P(r0)` 仍给 self；Q 用层 0 FDR 正式传到层 1 的 `P(r1)`，反向向量在 FP32 反射后返回原 dtype、无重裁。保留 r1、value、TopK、pre-bbox、FDR 累积、LQE 与原生 postprocess。观测真正传给 deformable core 的采样位置及 softmax，不以模块挂钩次数充作命中。采样位移按原 F₀ 各头权重计 1024 px；反射与舍入误差留存。
- 评分按原 B 图序而非出盘字典顺序。独立单模与重聚类三族同权池；所有阈值、重复去除、Top100、原场景区间、较短名单审计、严格 TP/FP 与新旧几何证据门保留。没有晋级生产的分支。
- 独立预算 420 GPU 秒、1080 核秒、1500 服务秒，6 GiB、5.5 GiB reserved、1 GiB 新盘，无 swap。必须先看到两代 IRX 实际成功、释放资源及 P0 CPU 恢复的完整核收，不把 FIFO 包装器 done 当实验结论。排入原持久服务，不独立抢 GPU；Full/Dense 长训 hold 保持。

另外只读核查：J 的四邻引导必须落在原 `deformable_attention_core_func_v2` 取值层，不动 offsets；实际三模态原图对齐、Depth 适用率、3×3 中位数成本与额外线程均未实测，不推定能进原预算。G 的原生 `_get_decoder_input` 确实对选点 content 调 `detach`，可按冻结方案干预，仍需批准原始无更新梯度探针；不以源码存在预断训练价值。两者不执行。
