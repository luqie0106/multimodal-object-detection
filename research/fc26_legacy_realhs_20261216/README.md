# FC26-Legacy｜单次比赛试验生产回执

[原冻结配方 §3](https://github.com/luqie0106/multimodal-object-detection/blob/b1d6bae1c7920dd179827b4d2c4d1a0df22bcd6d/research/near_zero_production_audit_20261216/README.md#3-申请序只有-1-个例外--1-个低优先储备) · [实际实现](https://github.com/luqie0106/multimodal-object-detection/tree/e369ad00bf6c3a4f78721c61aec63e130606ce1e/research/fc26_legacy_realhs_20261216/source)。

唯一锚点是 Train1400 IRX Real + SAM33 + Agree20 + HS，原包 SHA-256 `4c40c712141d2b979ea98515d959c297d7e3f609cf71314f42cab1250ec5473a`。全部 26 路和原来源顺序、46.5 总权重、WBF 原聚簇关系/置信度、两原生补框、32列 RealCredit、NMS90/Top100、SAM33/Agree20/HS 均冻结；只在**实际已经形成的簇**内，对历史家族坐标权质量做 max/sum 封顶。旧组固定 `0–11`、`16/17/21`、`18/20`；新增 R34、两条 LT、IRX 保持单例，不用变形坐标回头关联。不引入 G05、C22、E-SIDE、C4-AGE 或其他变体。不跑检测器、不训练、不扫参、不接触测试标签。只复用同图、同模型、像素提示完全相同的 SAM2.1 缓存。第一个分支只是生产例外；历史科研裁决不变。唯一提交由负责人自己决定，本次未打开提交页面。

准入先核实际生产 NumPy 1.26.4、ensemble-boxes 1.0.11 及历史源码哈希；直接对照 R44 原公式、原生 WBF、纯数值回执序列化。先复现原 1,000 张 Agree20/HS 文本，首 8 图真实原簇 trace 对照生产 WBF，再严格核对全部 1,000 张原 S0；最后一次正式重走 RealCredit、席位及原图证据后处理。原 FIFO 启动天选独立用户级 systemd，保留其他任务顺序、Dense/RF hold 和原包，Mac 与 SSH 断开不影响生产。

## 结果与资源

- 天选服务退出 **0**，共享 GPU 锁已释放。独立 Mac SHA/CRC、全部 1000 官方同名 TXT、每行六字段、合法类及数值、100,000 框及 Top100 全部通过。唯一 `results.zip` 为 **2,498,282 B**，SHA256 **`63f5a255795a2d1067b5d8f9006122b057d74f50bc40faf8cc9ff459cf5f74da`**。仅新包交付，未覆盖 61.7% 锚点和任一历史包；未代提交，榜分未知。
- 原始 WBF 得到 5,647,835 个簇（含未进 pre200），其中 129,324 个几何有变化。保留原簇次序及分数；后续重算见证和 Top100，不把这些簇数称为最终候选或 AP 救回。新 S0 99,980 行，44,410 行与原 S0 类别和几何全等；新 S0 SHA256 `0f529c9d5848b29777d1747614972203252b5882c1638271f06abfc5fb7d4f30`。
- SAM2.1 精确提示复用 **44,426 行**，其余 **55,554 个唯一提示**新推，全 1000 图编码；无检测器前向。HS 入选 5,429、挤出原主框 5,409。新旧最终 TXT 1000 图有变化，类别/坐标完全对应 46,755 行，六字段完全相同 41,695 行；仅用于生产核收，不是预测精度。
- CPU **656.595730 核秒（10.943 核分）**、GPU 持锁 **301.52499965 秒（5.025 分）**、服务墙 **661.836173 秒（11.031 分）**。主存峰 5,368,782,848 B（约 5.000 GiB）、CUDA reserved 3,772,776,448 B（约 3.514 GiB）、新增盘 14,680,993 B（约 14.001 MiB），无 swap，均在原硬限内。没有恢复重跑；Mac 监控一度断线后重附着仅用于读回执和交付，不影响天选持久运行。

[结构化终端与资源回执](evidence/production-receipt.json) · [准入](evidence/preflight.json) · [systemd真实退出](evidence/service-state.txt) · [包清单](evidence/submission_manifest.json)。
