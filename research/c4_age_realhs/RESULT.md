# C4-AGE 限定生产 | 天选和 Mac 双机验收

**一次正式执行通过，未提交。** 天选独立 systemd 退出 0，2026-12-16 21:59:55 北京（22:59:55 JST）；随后已拉取至 Mac，并独立重算 SHA、全量 CRC 和逐行格式。

- Mac Finder：`~/Documents/mmd/runs/production/c4-age-realhs-20261216a/delivery/results.zip`；天选独立保留同一原件。
- SHA256 **`079fa4de5d3c517c8f43b039af0e5d781a5397d5691fe5ac43a1e1d91d6932b5`**，2,494,695 bytes、1000 个唯一图名（与老锚点逐个相同）、100,000 框、12 类、每图最多 100。
- 独立使用原 61.7% Real+HS 包 `4c40c712141d2b979ea98515d959c297d7e3f609cf71314f42cab1250ec5473a`，1000 原 HS TXT 和 1000 原 S0 都精确复现。保留原包、其他 25 来源、Best79 及旧 IRX，不叠加 FC26/K，不动 `main`。

## 实际处理

- Train1400 C4 历史 E100/E120 checkpoint 实际 SHA、连续谱系、8,786/10,546 EMA 更新、98 个原生文件及 1000 RGB 文件完整验证。继承 β=1.8735581066304299，以 FP64 合成并转换原 dtype，BN 无重校准，派生张量 SHA `e18b92db0ed52449755cabb4d94f3daaba574163ad0f5eb3253a1a2d3428e563`。
- 首32图真实资源准入通过；共 1000 次原生 C4 RGB1024 FP32 前向，299,778 条原生框，无新训练或额外视角。候选 SHA `2fc615c2082a9fe31a2e2ac2569ec70e5c8a166d6e9012267515f3a0602f7e4e`。
- 只将原 Train2000 C4Full120 的零基槽 22 ×4（NMS70）与其 C4 原生旁路（NMS90、4/46.5）同时切到**同一份**候选。保留原 WBF 参数、RealCredit、TransferExpanded 和后处理；共26 路、总权重46.5。
- SAM2.1 编码 1000 图；真新唯一提示 60,501、真新行 60,679，精确复用原锚点 39,302 行（39.31%），只取同模型同图同实际提示。最终 5,414 HS 坐席，5,395 primary 被挤出；新旧最终 TXT 共1000图变化，类别和几何完全相同的行 41,553、六字段完全相同的行34,358。
- 这是 **Train1400 旧轨迹 + 年龄对齐**替换 Train2000 C4Full120，任何线上读数不识别 EMA 单独效应。未打开比赛页面、未提交，未宣称有线上改善。

## 资源和可复现回执

- CPU **1056.616 核秒**（17.61核分钟），服务墙钟 **1054.622s**（17分35秒），GPU锁 **484.297s**（C4 171.622、SAM 312.676）。RAM 触及 **8.0 GiB** cgroup 限额但成功退出，swap 0；CUDA reserved 峰约 **3.576 GiB**，新增盘约25.94 MiB。
- [systemd退出](evidence/service.json) · [完整资源和资产SHA](evidence/complete.json) · [FIFO](evidence/queue.json) · [输入谱系核验摘要](evidence/age_preflight_summary.json) · [原 S0](evidence/anchor_fusion.json) · [派生权重](evidence/age_weights.json) · [原生导出](evidence/age_export.json) · [同源双位置融合](evidence/fusion.json) · [SAM](evidence/sam.json) · [Mac独立验包](evidence/mac-package-verification.json)。
- 未归档逐图预测、图片索引、SAM 缓存或提交包到 Git。授权设备保留完整材料，Git 只保留合成代码和汇总回执。
