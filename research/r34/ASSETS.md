# R34-I 资产索引

原始输入与新大表均留在天选。目录 `~/projects/mmd/runs/research/r34-pricer-20261216a/`。[来源与哈希](evidence/a/identity.json) · [新大表 SHA256 与大小](evidence/a/assets.txt) · [预登记](PROTOCOL.md) · [代码](r34.py) · [预算准入](evidence/a/admission.json) · [运行回执](evidence/a/service.txt)。仅用于科研评分核对，不得作为推理输入。

* `source_order.npz`：原 B700 的图、场景、W0 原行图号、类、分、稳定排名、各场景抽样图权、每图各类 GT 数及原 W0、PAIR、P 全部 70,000 席 × 十档 TP 位。图序及 GT 归属同 [R29 大表](../r29/ASSETS.md)。
* `PAIR.npz, P.npz`：`block = 12 × 原图序号 + 类别序号`，仅保存至少一位 TP 状态改变的图类。未列图类在该臂下全零，不因重新匹配而重复定价。`prefix_support` 两列为是否存在严格正前缀、是否存在严格负前缀。`m,e` 分别为每块在入口与出口处的 **mAP12 总分**边际（已除 120，单位 pp）；`share` 是出口绝对质量中严格反号份额。`states` 各维为 606 份账本 × 12 类 × 10 档 × 5 个量（W0 AP、已执行臂 AP、召回差、入口边际和、出口边际和；均为该类该档的百分制或 pp，尚未除 120）。
* 606 份依次为全量、600 份原场景配对抽样和原五折，各项均用冻结动作。`service.txt` 为一次性独立服务，`active/exited` 仅保留退出记录，无运行中的工作。无新模型或部署输出。
