# SIB-0｜同图示例的几何机会足够，只有送审资格

**正式结果：PASS_SIB0_PROPOSAL_ONLY。** B700 上 **689 个图×类、494 张图、213 个场景、9 个常规类**满足冻结门；门槛为 40 个图×类、20 场景、3 个常规类（每类至少 5 场景）。这只说明有足够多可检验的问题。**没有生成一个新框、没有 AP、没有启动 SIB-1。** 若还安排一项新推理，我建议只送审[原 SIB-1](../README.md#sib-1一次有对照的真正检测暂不执行)，等负责人另批；不增设低样本类实验。

## B700 账本

700 图、290 场景、5,296 GT。原 W0 的 70,000 席从 RF2 已核验的原 P0 产物中直接读取，不重聚簇、不重评分。F₀/R/D 复用原身份、原 .001 和类内 NMS70。F₀ 的 .5 正示例请求先完全封存，再打开 B700 标签；每图每类只记一个机会。报告不保留按真值筛出来的逐图名单。

| 最低 IoU 档 | 机会图×类 | 图数 | 场景数 | 5 折机会 |
|---|---:|---:|---:|---|
| .75 | 366 | 291 | 140 | 58 / 68 / 76 / 81 / 83 |
| .90 | 616 | 454 | 199 | 119 / 116 / 116 / 132 / 133 |
| .95 | 687 | 494 | 213 | 139 / 130 / 129 / 141 / 148 |
| 任一档去重 | **689** | **494** | **213** | 139 / 130 / 130 / 142 / 148 |

- 1,366 个无标签请求：**756** 个真示例且图中有另一个同类 GT，**417** 个真示例但没有另一个同类，**193** 个示例相对官方标签错配。后两类占 44.7%，正式 SIB-1 必须原样留在评测中；其新输出也会产生 FP 或挤掉既有检测。不能用 GT 选择提示或成功请求。
- 任一档最大场景占 30/689（4.35%）。.75 本身仍有 140 场景、7 个各自覆盖至少 5 场景的常规类，不只靠 .95 或两类过门。各类并集机会以 person 240、animal 192、car 96 为主，另有 light 53、sign 37、bicycle 24、seat 20 等；tricycle 为零。逐档机会不能相加，也不是 mAP 预估。
- “机会”只指另一个同类 GT 在旧 F₀/R/D 的准入候选及旧 W0 中都无达标边，且存在一个与示例完全不交的合法矩形在该档达标。这个矩形来自几何上界，**不是 SAM 输出**；不改评分标签、不把该矩形放进候选，也不把它当 AP 上界。B700 长期被用作开发集，过门不等于盲测。

## 原 FIFO 与资源

北京时间 **2026-12-16 19:47:59–19:48:05**，TX 在 **C22、E-SIDE 均结束后**领取，实际子进程退出 0。唯一有效[执行源 0047548](https://github.com/luqie0106/multimodal-object-detection/tree/0047548999f1dd0d07a9530a06e0791dbc2a421f/research/exemplar_sibling/sib0)，沿[原合同 889e246](../README.md)。Dense 和 RF Full 两个 hold 原样留存。

- CPU **5.6176 核秒**，子进程墙钟 **5.7024 秒**，FIFO 从领取至 done 约 **6.17 秒**；cgroup 峰值 **364,929,024 bytes**，禁 swap，绑一逻辑核、低优先级，盘约 0.3 MB，**零 GPU、未获取 GPU 锁**。systemd 提示显式 CPUAccounting 已废弃，但仍正常返回 CPUUsageNSec；仅使用真实读数。
- 初次登记碰到原 FIFO 的已取消占位检查并在入队前拦下；仅更正占位识别，成功登记后在尚未领取时更正 systemd 服务参数兼容，未改 [survey.py](survey.py) 或阈值，没有重跑。原终态与数据 SHA 已核对；没有任何图像读取、H600/Test1000 读取、模型下载、拟合、推理、生产变更或 main 修改。
- [完整汇总](evidence/sib0.result.json) · [登记](evidence/queue.json) · [实际源](evidence/source/ready.json) · [子服务回执](evidence/service.json) · [持久日志](evidence/service-transcript.txt) · [FIFO 阶段](evidence/fifo/sib0.result.json) · [终态与哈希](evidence/terminal.txt)。无标签请求只留在 TX 独立运行目录，248,455 bytes，SHA256 `9b656b9c4fc61977ca2ee3e8cf1d752d207b6409c5feb06042417c41b562092a`；不把逐图坐标、标签或预测推 Git。

## 并行只读：Depth 合同仍未确认

[ZED 厂家样例](https://github.com/stereolabs/zed-sdk/blob/master/recording/export/svo/python/svo_export.py)的一个模式确实会选毫米、读取深度并转成 uint16 PNG；另一个模式导出[归一化 8 位显示图](https://docs.stereolabs.com/docs/development/zed-sdk/modules/depth-sensing/using-the-api#displaying-depth-image)，显示图的黑端可表示远处。因此竞赛 PNG 的位深/量级与毫米相容，**仍不能证明组织方用了该模式或无后处理**。[J 的旧回执](https://github.com/luqie0106/multimodal-object-detection/blob/11d8df8813b57dc9ed7d97613a69baa641e433a8/research/native_information_r2/execute_j/J_RESULT.md)仅对 647 张 uint16 PNG 的正码投票，53 张 JPEG 弃权；有效票占被查 P3 采样位置 43.98%。这是算法掩码，不是设备有效值证书。旧 [R47](../../../docs/MMD_Depth_geometry_preflight.md)的边缘相关不提供相机标定。没有赛事导出定义、无效码表和图像坐标映射，本轮**未做反投影**。
