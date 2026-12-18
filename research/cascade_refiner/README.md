# CAS-R 工程与排重回执

目标：先证明在真实 WBF 父框下，能从高分辨率 RGB 空间特征获得可泛化的修框收益，而非用短训头重复旧坐标信息。模型简洁，并不是完整 Cascade R-CNN。原作者 [论文](https://arxiv.org/abs/1712.00726)、[作者配置](https://raw.githubusercontent.com/zhaoweicai/Detectron-Cascade-RCNN/master/detectron/core/config.py) 的三级训练门为 .50/.60/.70、逐级重取 ROI；本文只移植逐级匹配思想，两级 .60/.75，固定 WBF proposals、类别、排名和输出容量。无外部权重或训练样本。

| 历史路线 | 已观察的结果/实质差异 |
|---|---|
| [BBRefinement B1](https://github.com/luqie0106/multimodal-object-detection/blob/329897123b39e57ec40d2d26678ab9ad862c62d8/research/bbref_b1/RESULT.md) | −4.3564 pp；从 GT 抖动生成训练框，240px 原图裁片、EfficientNet 池化、一次绝对回归，几乎全改。最相近的负证。本路线在真 WBF proposals 上训练和重匹配、保留空间坐标、不强改，但同样可能遭遇训练提案成熟度不匹配和错误 GT 关联。 |
| [R24-A Q-B](https://github.com/luqie0106/multimodal-object-detection/blob/15d06dcbac5987a565ca458df70e59d40fd696bc/research/r24_a/RESULT.md)、[Hybrid-QF](https://github.com/luqie0106/multimodal-object-detection/blob/c4905a2913bef759c68d899096dd12dd85ba5ec5/research/hybrid_qf/STAGE_A_FORENSIC.md) | 检测器内部 query 解码和联合门控；本试验不注入 query，不替换或删去预测身份，提取 ROI 的骨干和检测器头严格隔离。 |
| [V-STRIP](https://github.com/luqie0106/multimodal-object-detection/blob/bb1ed5ce6a774d6db14b94aa868aea87c9c5df4f/research/practical_ap/V_STRIP_RESULT.md) | +.032916 pp，跨零。已有八动作菜单，RGB/IR 手工边带验证，不学习连续的 4 边新坐标。CAS-R 新变量是 1280 空间拓扑对均值广播；不因此推定视觉一定可用。 |
| [HPR-DC](https://github.com/luqie0106/multimodal-object-detection/blob/2bab54adeeb5a49b4da778b42e2ae71ad9ad6376/research/hpr_dc_cpu/real/README.md) | 原生 DETR 内容 query 内的细粒度条件化空间更新，检查模型原生前向/训练；CAS-R 不训练母体、不取检测器内部 query，冻结外部 WBF 席位。二者共享局部视觉信号概念，不能重复宣称独立证据。 |
| [SAM及历史一致性](https://github.com/luqie0106/multimodal-object-detection/blob/f6289452a72cd1396afdca45afb356f7be72dc63/docs/MMD_history_asset_reuse_20261213.md#L13) | SAM 从分割结果估计框，提示变化要验缓存；CAS-R 只训练 box 标签的条件残差，不调用 SAM、无 masks 且分数不变。SAM 对齐不等价于比赛 IoU，未来成熟迁移需独立检验交互。 |

## 真实准入

原版 smoke 和最后补上候选、历史实现哈希及权威 WBF 等价验证的 sealed smoke 合计 **33.054 核秒 / 36.391 秒服务墙钟**。封存 smoke：一道真实 A700 RGB 图、三族实际 WBF 的32个可动框；加载 F_A EMA 严格权重身份，真实 1280 P3 特征张量 1×256×160×160。两臂各真正反传及执行一次 AdamW，两个门各有2个正例，梯度范数 0.418942/0.392213，冻结母体无梯度。未改框在零初始化逐元素恒等。单核、GPU 不可见、零 GPU、无 swap。详见 [JSON](cpu-smoke.json)及[服务核收](cpu-smoke-service.txt)。此 CPU 测试不评 AP，未运行 B700。审批调整的 700 步只影响外层正式循环，不改已验证的内核。

- [正式范围、受限对照、资源预算、止损与训练过的1280端点隔离](PROTOCOL.md)
- [主干与 ROI 拟合](refiner.py)、[素材与正式评分入口](run.py)、[原 FIFO 使用的一次性隔离负载](supervisor.py)
