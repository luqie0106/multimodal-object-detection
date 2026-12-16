# C22-noR1 一次性比赛生产｜离线验收

按 [38a3f87 §3](https://github.com/luqie0106/multimodal-object-detection/blob/38a3f87a07f0734240661a5863128aff57b7e1cc/research/member_set_audit_20261216/README.md) 和 [冻结实现 f59db65](https://github.com/luqie0106/multimodal-object-detection/tree/f59db65c41f584a1c2a3d4bf5bec81f18ddd9a46/research/c22_nor1_20261216/source) 执行。独立目录，原 FIFO，`mmd-c22-nor1-realhs-20261216a.service` 于 2026-12-16 19:32:12 北京时间由 systemd 接管，退出 0。无检测器前向、训练、标签、H600、配方调整或重复生产。仅产生一个候选；比赛提交由协调者独立核对，离线结果不代表线上成绩或科研通过。

## 复现、输入与唯一干预

- 原 Train1400 IRX Real + HS 的 61.7% 锚包未动，SHA256 `4c40c712141d2b979ea98515d959c297d7e3f609cf71314f42cab1250ec5473a`。核验正式来源、检测器与预测身份，旧 26 路从原生候选重算，S0 1,000/1,000 完全相同，原 SAM33 + Agree20 和 +HS 逐图 TXT 字节相同。[回放证明](evidence/anchor.json)
- 只撤 `r1full_1280 / r1full_1280_flip / r1full_1536 / r1full_tiles_2x2`，留下原槽 0–6、11–25，原顺序和绝对权重，非虚拟空流。WBF 用 22 路实际总权重 45.068181818182，C4Full/Best79 原生旁路均保持 4/46.5，不跟随分母变化。R6/R7 仍以原身份供冻结 32 维 TransferExpanded/RealCredit 使用。重新聚簇及 NMS90、Top100，原 SAM33、Agree20、HS 不变。
- 旧→新 WBF 聚簇输出行数 5,647,835 → 5,582,601，按完整有序框和分数比对，1,000 图变化。S0 共 99,994 席，同类同坐标保留 86,545，完整输出有变化 1,000 图。差异仅为生产核验，非 AP 估计或错误归因。
- SAM 2.1 逐图核验原模型、协议、原图身份及实际像素提示。严格复用 86,573 行（86.578%），对 999 张图重新编码和补齐 13,420 个唯一新提示（13,421 行）。最终 HS 入选 5,419，挤出 5,413 席。最终 1,000 图变化，同类同坐标 86,473 行、六字段全同 7,804 行。

## 交付与资源

- 唯一 `results.zip` SHA256 `005416e736e2f46745e46a614335b43eed8bd7210958c34bc9a9b4e9656c4dc4`，2,497,707 bytes。两机 SHA256、CRC 通过，1,000 个与原包同名的平铺 TXT，100,000 框，0–11 类、六列及归一化坐标和分数合法，每图最多 100 框。仅回执上 Git，原始包、模型、测试预测和缓存不上 Git。
- CPU 10.4584 / 24 核分钟，GPU 互斥锁 3.5514 / 10 分钟，服务 10.5918 / 32 分钟；主存峰值 5.817 / 8 GiB，CUDA reserved 3.842 / 4.6 GiB，swap 限额 0；终态记录前任务文件 13.75 MiB，上限 1.5 GiB。GPU 锁已释放。
- [完整结构化生产回执](evidence/production-receipt.json) · [交付清单](evidence/submission_manifest.json) · [参数表](source/frozen-plan.json) · [原权重表](source/parent-slots.json)

不改历史 STOP 或科研侧 BLOCKED，不据本次成绩自动试其他配方。原最佳包永久保留。
