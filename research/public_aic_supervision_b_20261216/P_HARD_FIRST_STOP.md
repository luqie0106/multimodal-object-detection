# P-hard 第一次执行｜CPU 资产读取工程停止，无科研裁决

**工程停止（ENGINEERING_STOP），零 GPU、零模型更新，没有 B700 AP 或科学裁决。** 2026-12-16 22:22:50 JST，原 FIFO 的 `p-hard-20261216a` 由天选独立 `mmd-p-hard-20261216a.service` 接管，服务退出 1。外层 FIFO 回执退出 0 表示一次性流程已收妥失败回执，不代表准入或实验成功。已释放资源，未打断其他任务或更改 Dense/RF holds。没有自动重试。

- 执行实现 `ba26261daa391b08ec837245816d816c83440222`；事前修订 `dcb505d4ea1e3a25d77dbf27c163a22cfb0c656a`，未改任何科研门或评分风险定义。CPU 用既定 prodenv；哈希、B700 Canonical ID 和 CPU package 检查已产生 `inputs.json`。在正式行级复现开始前，可信历史 C 评分缓存的 `pickle.load` 抛 `ModuleNotFoundError: numpy._core.numeric`。尚未测试 F₀/C 预测行的等价性，更不是模型或实验结果。
- [准入日志](evidence/p-hard-20261216a/admit-transcript.txt) · [完整回执](evidence/p-hard-20261216a/complete.json) · [systemd](evidence/p-hard-20261216a/service.json) · [原 FIFO 收妥回执](evidence/p-hard-20261216a/fifo/p_hard.result.json)。完整回执 SHA256 `5fb5faad3ac9dca80272fb12a2e52e8da851b1ad25dec9dda519cd62ae65bdcf`。
- 任务内部资源：CPU **4.646273 核秒**，墙钟 **5.418917 秒**，主存峰值 **1,423,937,536 字节**（约 1.326 GiB），新增盘 245,760 字节，swap 0，持锁 GPU 0 秒。独立 systemd 外层实际总 CPU **4.674 秒**、墙钟 **5.457 秒**，若批准恢复应按较大值计入累计上限。没有 `train.json`、新 checkpoint、候选或正式评分。

## 只读定位与最小修复建议（未应用、未运行）

可信 C 缓存 `score-internal.pkl` 26,216,815 字节、SHA256 `afea66fffac1cfd895739bc95b56f0cd5715d889ea595991925dcdede8c6f73d`。静态校验定位到字节偏移 11,738,023 的 protocol-5 STACK_GLOBAL，只观察到 `numpy._core.numeric._frombuffer`；没有观察到其他需要兼容的 `numpy._core` 条目。只读检查天选 NumPy 2.2.6 及 1.26.4 中两处实现均为 `frombuffer(buf, dtype=dtype).reshape(shape, order=order)`。旧制名字在 1.26.4 位于 `numpy.core.numeric`。这条别名并不重建 GT、改变精度、重排候选、重新计算公式或转换缓存，仍由同一 pickle 提供字节缓冲区、dtype、shape、C/F order。

若负责人仅批准兼容后一次续跑，建议给**这一份可信原封存文件**增加局部读取器：先在同一只读文件句柄核 SHA 白名单并 seek 回首，再调用专用 `pickle.Unpickler`。只在 `find_class` 遇到**唯一已见（module, name）==("numpy._core.numeric", "_frombuffer")** 时，返回 1.26.4 的 `numpy.core.numeric._frombuffer`，遇到其他 `numpy._core` 路径直接拒绝；其余全走原父类。两处 C cache 消费使用同一局部读取器，旧 base cache 和其他文件仍按现有读取，不修改全局 `sys.modules`、prodenv、官方 E05 或旧封存字节。不记录副本、不迁移历史资产、不新增别名/矩阵转换或精度容忍。

兼容只解决反序列化入口，**不假设 C 历史预测与 prodenv 回放相等**。若获恢复批准，仍必须用冻结 production NumPy 1.26.4 / ensemble-boxes 1.0.11，核 F₀ 和 C 的 700 图原始 stem、行内顺序、类别、分数、坐标、C 成员谱系与精确 AP，一项不符继续工程停止。只有通过原工程和首批准入后才有一次唯一 700 步训练资格，全部已用成本计入原硬限。现在没有续跑、新定权或任何新科学结果。
