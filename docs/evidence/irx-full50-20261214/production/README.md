# IRX-X Train2000 Final50 · 固定比赛生产验证

此轮只测试 Full50 权重能否替换现有 61.7%（带 HS）/61.2%（不带 HS）配方的 Train1400 IRX ×2 槽。Real 使用原 RGB+IR，Zero 用原像素全黑 IR 后走相同归一化。各进行一轮 Test1000 检测前向，各输出 SAM33+Agree20 及 SAM33+Agree20+HS；总权重保持 46.5，其余候选、融合头与后处理冻结。使用 [训练回执](../train/complete.json) 已确认的连续 Final50 EMA（50,000 次，非 Best）。不使用 SAM 3、SW1、MG、H Depth B 或 U1。

- 2026-12-14 北京时间 19:36:54 启动、19:53:19 完成，天选 RTX 5050 串行持久化队列，全部阶段实际退出 0。GPU 相关两阶段共 534.86 秒墙钟（包括加载与产物写出）；检测器 Real / Zero 各 55.35 / 54.03 秒累计前向计时；SAM 提取 393.50 秒内部墙钟，CUDA 峰值 reserved 3,742 MiB。
- [SAM 2.1 缓存回执](geometry-cache/receipt.json)：Real / Zero 分别复用 54,091 / 54,010 个完全匹配的旧提示；90,225 个新唯一提示，另通过两路去重省下 1,624 行提取。只使用与原图及提示完全匹配的缓存。
- [冻结生产计划](source/frozen-plan.json)、[冻结门](source/frozen.json)、[队列配置](source/job.json)、[完整生产回执](complete.json)、[退出记录](job/)。所有 ZIP 留在天选，[独立验包](independent-zip-validation.json)已验证 CRC、SHA256、完整 1,000 图 ID 与旧冻结锚点一致、12 类和 Top100；Mac 复制不改变冻结包身份。GitHub 只保存紧凑回执，不含 ZIP、权重、逐图候选或数据。
- 不读测试标签、不选轮、不拟合或搜索参数。不代交榜单，线上分待负责人实测；H600 已包含于 Train2000，不作为独立评价。历史 IRX 科研裁决不变。

| 生产包 | 天选 SHA256 |
| --- | --- |
| P13-swap3-IRXFull50-real-SAM33-Agree20 | `a8c70daaab99b5dbb89f03f4dbb72d0dbdd13d0fa71491096bdbb4a126357352` |
| P13-swap3-IRXFull50-real-SAM33-Agree20-HS | `8c9a866ff9975d71ba8f29fe0fa5eee828da81b4623ba8e2b988821bd4c4ec88` |
| P13-swap3-IRXFull50-zero-SAM33-Agree20 | `80cf658d96883beea93f0a1517ff2ac7f918a2606f0c74c8dcc2176d6bbe765a` |
| P13-swap3-IRXFull50-zero-SAM33-Agree20-HS | `23288bbcb1e6d208c9ca8ce79a3ebb07ef3759cd2557fb8636aa534f9c8b0052` |
