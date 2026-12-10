# ECDet-X 生产推理与冻结配方交付（2026-12-10）

授权范围：Test1000 生产推理、固定配方融合、提交文件生成与完整性验收。未训练、未搜参、未重拟合质量头、未上传竞赛平台。ECDet-X 官方 O365→COCO 预训练权重的赛规资格由用户在会话中确认（项目自身对赛规的解读，非赛方确认）。H600 为无 Full 的 OOF 代理，且有历史选择偏差；全部 7 条配方 H600 增益仅 +0.11…+0.18pp、区间跨零，不据此承诺线上提升。

## 交付（7 个 results.zip，全部 exit 0）

提交文件在天选 `/home/luqie/projects/mmd/runs/ops/ecdet-production-20261210/run/<配方>/results.zip`，不入 Git。完整 SHA256、成员与来源缓存见 [receipt.json](evidence/ecdet_production_20261210/receipt.json)。

| 建议顺序 | 配方 | 基底/tau | 生产总权重 | 框数 | results.zip SHA256（前16位） | H600 代理 mAP / Δ(vs 匹配对照) |
|---|---|---|---:|---:|---|---|
| 1 | V37-dual22-familyRGB4-ECDet2 | V37 / .001 | 42.5 | 99842 | `da0308e9d5ab93b2` | 60.553 / +0.114 |
| 2 | V36-dual22-addRGB2-ECDet2 | V36 / .001 | 40.5 | 99889 | `8051c49fbdc00b34` | 60.540 / +0.110 |
| 3 | P13+ECDet2 | V38 / .001 | 46.5 | 99983 | `711f6ba58f020073` | 60.360 / +0.183 |
| 4 | P3+ECDet2 | V36 / .001 | 38.5 | 99911 | `1daf2e39da18e88a` | 60.426 / +0.166 |
| 5 | P4+ECDet2 | V36 / .001 | 38.5 | 99997 | `d35c7919bdeb273c` | 60.487 / +0.141 |
| 6 | P2+ECDet2 | V38 / .001 | 42.5 | 99947 | `1f58550c0ee30c20` | 60.362 / +0.126 |
| 7 | P23+ECDet2 | V35 / .05 | 38.5 | 98114 | `725e9adac4716bb2` | 60.250 / +0.108 |

顺序依据：先交 Codex 冻结的两条主候选，其后五条已有线上 60.4% 配方的 ECDet2 追加版按预声明的 H600 配对增益排序。五条的增益彼此在噪声量级，顺序不构成配方选择，线上成绩不得反向调整配方。

总权重已含恢复的 Full4（R34，基础 20 路流末位）。例：V37 = H600 总权重 38.5 + Full4 4 = 42.5。五条 P 配方除 ECDet 追加权重 2 外与原生产配方完全相同；0 条等价重复。

## ECDet 推理（仅一次，7 条共享）

Final50 EMA `final.pth` SHA `3359122d…0ece4b`，last_epoch 49，EMA updates 35000，官方初始化 SHA `be9c77cd…`。RGB 1024、BF16 前向、FP32 原生 PostProcessor、raw Top300，与 H600 导出同一 adapter（SHA 与部署 SHA256SUMS 一致）。Test1000 1000 图逐文件按身份核验，未读标注。结果 299978 行（每图 297–300），无非法行，缓存 SHA `d2c333c2…14b1b4`。GPU 导出耗时 93.1 s，峰值显存 437 MiB，exit 0，持有共享 GPU 锁。融合前 raw Top300 经 conf≥.001 与类内 NMS70（256696 行）后进入 WBF，不预截 Top100。

## 复用与新增缓存

新增：ECDet Test1000 raw Top300（1 份）。复用：R45 Final/Best（`r45-test1000-20261207`）、Final60 RGB（`rpsb-final60-production-20261208`）、既有全部基础流与 all600 部署质量头。未补推理其他任何成员。

## 融合与验收

沿用 Final60/R45 生产框架：WBF IoU .75 avg、各配方原 tau、C4/Best 预算缩放、all600 质量头、质量 NMS90、Top100，参数全部冻结。每条配方先在同一代码路径重建不含 ECDet 的对照，要求与已交付 results.zip **字节一致**，7/7 通过，再构建 ECDet2 版本。

逐条验收通过：zip 含 1000 个 txt 且图像身份与 Test1000 一致；每图≤100 框；类别 0–11；无 NaN/Inf；总权重与冻结生产总权重一致；头 SHA 与冻结部署头一致；zip SHA 在天选重算与登记一致；工作负载 exit 0。仍有 ensemble-boxes 对历史输入零面积框的警告，与 H600 研究一致，未清洗。

融合 attempt04 墙钟 29 分 54 秒（含约 125 s 基础加载；每条含对照与 ECDet 两次构建，进程内串行，峰值 RSS 5.07 GiB）。

## 失败尝试（均保留）

| attempt | 结果 | 原因 |
|---|---|---|
| produce-01 | exit 1 | `produce.py` 将 ROOT 解析到 `runs/ops`，未构建任何配方 |
| produce-02 | oom-kill | MemoryMax=10G、swap 0，3 进程 fork 池复制候选库，首条配方内被杀 |
| produce-03 | 断言失败 | 我的验收把 Full4 重复加了一次（基础权重表已含）；融合本身正确，仅修断言，未放宽容差，输出弃用重建 |
| produce-04 | exit 0 | 进程内串行 workers=1，7/7 交付 |

## 边界

H600 增益来自有选择偏差的无 Full 代理，两条主候选场景区间均跨零；本次不证明线上提升。ECDet 权重赛规资格为项目解读而非赛方确认。提交由用户自行上传。脚本在 `work/ecdet-production-20261210`（`research/ecdet_production_20261210/`）。
