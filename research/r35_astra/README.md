# R35 Astra：V16 剩余错误独立 CPU 研究

主实验：在 Windows 复放实际 V16 的 19 路 H600 输入及五个原 R31 OOF 头，逐图追踪真实 WBF 簇和最终错误。固定生产参数，不拟合任何头，不生成 Oracle 修正预测，不进行新检测器推理。

```powershell
# Windows 项目根；每次必须使用新 attempt
pwsh -NoProfile -File research/r35_astra/launch.ps1 -Attempt census-01
```

运行根 `runs/research/mmd-r35-astra/<attempt>/`。`logs/` 分别保存 stdout、stderr、exit_code；`evidence/` 保存 summary、execution、逐目标和逐检测诊断 gzip。任务由 Task Scheduler 执行，可与 SSH 断开；单 Python 进程，BelowNormal，数值库最多 2 线程，worker=0，CUDA_VISIBLE_DEVICES=-1，断言未导入 torch。每图检查物理可用内存至少 2 GiB、本进程 RSS 不超过 1800 MiB；不足时研究退出，不操作其他任务。原候选只读一次，簇逐图处理，无完整图片解码、checkpoint 读取或大分布缓存。

## 计量边界

- `input` 是 V16 **实际 post-NMS** 19 流；W 为完整 FullLocal-A，不能叫全历史 raw union。R6/R7/X 额外报告各自 NMS 前后；不宣称观察到 YOLO pre-NMS logits 或所有 query。
- `eligible` 是原库 prefilter 的实际候选（裁边、跳过退化框和原 skip threshold）；`full` 是全部 WBF 簇；再分原 cutoff/validity、前200、原分数100、RealCredit100。
- 几何覆盖为每个 GT 独立取最大同类 IoU，允许候选复用，**不是一对一 recall/AP**。逐 GT backward partition 互斥，但只描述最后一次可用阶段，不是可加因果 AP 损失。
- 最终检测错误按固定阈值 .50/.75/.90/.95 分别匹配。顺序：TP → duplicate → high-IoU classification → same-class localization（≥.1）→ class+localization（异类≥.1）→ background。不是安装或运行原版 TIDE，也不报告 TIDE 的 isolated dAP。
- 每类、每阈值匹配表重建原项目 AP101，必须与已保存 V16 分数的 48 项完全一致（1e-12）；每图 WBF trace 与官方 `fuse` 必须逐框相等，OOF 输出必须与冻结保存预测逐框相等。
- FP 同时报 top10/top20/all100 和每类最后一个 TP 之前的数量，避免极低分尾部淹没问题。FP 数量仍不是 AP 影响，不能用数量大小推断 GPU 收益。
- 原图面积按 32²/96² 分组，另列 square1024 短边尺寸代理；不称标准 COCO APs/m/l。场景复用既有 364 组和 novel/shared 分片。
- 三模态 YOLO 的实际色序为 visible BGR / IR BGR / depth；Route2 为 RGB / IR；强 X/W 为 RGB/ImageNet。家族比较不是等容量模态因果消融。

## 停止与交付

固定一次 census 足以区分候选不足、融合几何、截断和类别/竞争的资源优先级即停止。参考 R22～R34 既有负结果及论文提出下一项 GPU 方案，不为了填满实验矩阵重新计算 V10 Oracle、重开 WBF/置信度搜索或等待 R34。

小型报告/运行原件复制到 `docs/evidence/r35_astra/`；候选、逐检测/逐目标大表、头、环境保留在已忽略的 `runs/`。本研究只拥有本目录、`docs/MMD_R35_astra_research.md` 及 `docs/evidence/r35_astra/`。

## 完成后的定向补查

初次census中错类条数较大，故追加一次 `focused.py`，仅读取保存最终预测和census表，区分错类是否领先同目标正确框、较差同类框是否领先高IoU TP，以及模态组独有几何。通过 `focused.ps1` 前台SSH运行但stdout/stderr直接分离到日志，耗时2.672秒、退出0；没有重跑WBF或新AP变体。补查路径固定 `focused-01`，拒绝覆盖；复验须复制到新输出路径。结论和停止决定见 `docs/MMD_R35_astra_research.md`。
