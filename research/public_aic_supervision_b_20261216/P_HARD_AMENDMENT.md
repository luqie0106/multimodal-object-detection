# P-hard v1.1｜负责人批准后的事前修订

2026-12-16 21:56:52 JST，批准消息 `Sentinel_d3f291529c9c8191b1172e2fcd8523f4`。继承 [0ed88ba v1](https://github.com/luqie0106/multimodal-object-detection/blob/0ed88ba7819cbeb5bba0cb63d00c22dc578f1fd3/research/public_aic_supervision_b_20261216/P_HARD_PROTOCOL.md) 的其余内容。本次变更记录在正式实验、预测与评分产生前，适用于本次 P-hard 一次，不改任何历史协议或裁决。

- 删除 v1 §4 的 **池 ΔAP50≥−0.10 pp、池 Δ(AP90+AP95)≥0** 两项硬门。两项及其相对 F₀、C 的实际变化仍完整报告为风险，包括各层阈值变化、高排正确框损伤、重复与背景 FP；它们不单独决定晋级。
- 保持其余门不变：正式池 mAP12 主差 D≥+0.10 pp、95% 场景配对区间下界 >0、≥4/5 场景折为正；单模 mAP12 不低于 C，池 mAP10 及名单等长敏感性相对两参照均为正。D 的参照在每次重采样内取两旧端点更强者。不增加评分臂或规则，不根据风险读数改参。
- 仍只新增一个 700 步训练臂，复用 C / F₀，GPU 6 分钟、CPU 12 核分钟、墙钟 10 分钟、主存 7 GiB、reserved 4 GiB、新增磁盘 1.5 GiB、swap 0；首准入、失败、收尾均计。只在完整安全空档运行，不抢占 K 生产、夜训或已运行作业。DINOv3 保持后备。
