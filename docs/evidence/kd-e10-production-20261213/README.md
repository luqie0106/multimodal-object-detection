# KD-e10 固定同槽生产

原授权生成一份 **P13-swap3-KD10x2-SAM33-Agree20**。科研结案不变；本次为独立比赛生产，不用线上或 Test1000 反馈拟合任何参数。

- 比较锚点为 P13-swap3-RGB60x2 + SAM33 + Agree20（用户回报 61.1%），不是 61.6% HS。保留同一权重 2 的 WBF-only 槽、总权重 48.5、原融合头、NMS 与后处理；仅换成 KD-e10 EMA。
- 现存同身份候选未找到；原生 CPU/GPU 推理入口仅将固定状态改为 Final10 / 7,000 更新。完成 1,000 图 RGB1024 FP32 无标签原生导出，耗时 304.58 秒。EMA SHA：`a9b0dea4eb45e91db58a48f5a5951c630ff29cb583b4be4709e33ffaec4e0118`。
- 原 RGB60 SAM33 + Agree20 的 1,000 TXT 逐字节重放通过。SAM 缓存按同图完整像素 XYXY 复用：57,924 行命中已有提示，其余 42,028 行；实际新增 42,028 个唯一提示，SAM 提取阶段 275.60 秒。未改 33% 或 Agree20。
- 完整服务墙钟 895 秒，Mac SHA/CRC 与 1,000 图检查通过。ZIP SHA：`47219e9e72bb27b1fedbe55581b07976d0bf24652006f4c69f4bd6d4715502b9`。未代提交，旧包未改。

Mac：`~/Documents/mmd/runs/production/kd-e10-production-20261213/delivery/P13-swap3-KD10x2-SAM33-Agree20/results.zip`。

[融合](fusion.json) · [SAM 复用](sam.json) · [交付](delivery.json) · [资源实耗](resources.json)。

**另行授权的 HS 轨道**已从同一批 KD 候选、融合结果和 SAM 缓存派生，未新增任何推理或 SAM 提取，不含 SW1。[HS 生产配方及回执](hs/README.md)。两包均只同步 Mac，未代提交。
