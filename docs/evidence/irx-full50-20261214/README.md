# IRX-X Train2000 Final50 完成回执

运行 ID：`irx-x-train2000-full50-20261214a`。2026-12-14 在天选 RTX 5050 上从官方 O365→COCO 权重重新初始化，真实 RGB+IR；零初始化 IRStem，重建 12 类分类头及 DN embedding，不从 Train1400 续训。项目训练入口部署于 `ac47d7d3322fec9cf3053f5074050973424588e0`，固定 EdgeCrafter 源码为 `d8752b75c9beaecfcdd0e5cd207bae3b6946ae23`，实际 FP32 loss 保护补丁身份见运行回执。原执行 Astra 子代理无法恢复，阿点直接接管最终核收与归档，没有重新执行训练或准入。

## 实际结果

- 北京时间 12:11:07 启动，17:56 完成；训练回执墙钟 20,701.41 秒（5 小时 45 分 1 秒），另有约 5 秒的终点记录阶段。
- 训练与终点记录进程均真实退出 0。连续完成 50 轮（e0–49），每轮 1,000 次；Optimizer、EMA、调度完成计数均 50,000，EMA 无脱离 optimizer 的更新。G0 计入第一个有效步，不另补一步。第 2 次调用 LR 为零是已审查的原生日程，非零 LR 调用 49,999 次，不是 AMP 跳步。
- CUDA 峰值 allocated 4,785.16 MiB、reserved 5,166 MiB；GPU 资源以框架计量为准，不等于整卡采样值。训练主进程 RSS 峰值 2.59 GiB；所属服务 cgroup 内存峰值 9.00 GiB（不是单进程），记录的 cgroup Swap 峰值 0 字节。
- 最终权重只用连续第 50 轮 `final.pth:ema.module`，无 Best 回载。天选路径：`/home/luqie/projects/mmd/runs/production/irx-x-train2000-full50-20261214a/train/final.pth`。终点记录 SHA256：`12a8108c18d35c9b1eba76f010b37310e3702f3619d4865c6c04e298b6bc1370`。权重未上传。
- G0 初始 logits / boxes 的最大绝对差均为 0；裁剪后 IR 梯度范数 0.0167283，首步 IR 权重变化 L2 为 0.00179882，EMA=1。

## 生效配置及差异

Train2000，1024×1024、batch 2、累积 1、BF16 autocast、FP32 loss、GradScaler 关闭、梯度裁剪 0.1。AdamW β=(0.9,0.999)；EMA decay=0.9999、warmup=1,000、start=0。FlatCosine warmup=2,000 步、flat=24 轮、末段 LR 为 base 的 0.5；零基 e24 退出 Mosaic，e48 退出其余指定强增强（仍保留翻转）；MixUp 关闭。

| 组（零基） | 实际范围 | 基础 LR | Weight decay | 张量数 |
|---|---|---:|---:|---:|
| 0 | Backbone / Projector，衰减组 | 2.5e−6 | 0.000125 | 56 |
| 1 | Backbone / Projector，不衰减组 | 2.5e−6 | 0 | 109 |
| 2 | Encoder / Decoder / bbox / FDR 等，衰减组 | 5e−5 | 0.000125 | 131 |
| 3 | Encoder / Decoder / bbox / FDR 等，不衰减组 | 5e−5 | 0 | 229 |
| 4 | 分类头 / DN embedding，衰减组 | 5e−4 | 0.000125 | 6 |
| 5 | 分类头，不衰减组 | 5e−4 | 0 | 5 |
| 6 | IRStem | 5e−5 | 0.000125 | 1 |

对照[方案](../kiro-round15-u1-20261214/train2000-proposal.md)及[独立准入](../kiro-round15-u1-20261214/train2000-admission.md)，未发现实际生效训练配方的偏离。工程适配为 Train2000 / 1,000 步每轮 / 50,000 步时钟、IRStem 安装和终点回执接口，不改变科研变量。本次从头连续运行，未发生实际断点恢复；不把准入验证当作本次重启实测。

## 原始证据

- [终点回执](train/complete.json)、[完整运行回执](train/run_receipt.json)、[训练退出回执](job/train.result.json)、[记录退出回执](job/record.result.json)
- [实际 IRX 配置](train/irx_config.json)、[根配置](train/train2000.yml)、[G0 首步](train/g0.json)
- [完整 50 轮结构化训练日志](train/epoch_log.jsonl)，含逐轮 loss、LR、时钟、显存及 CPU/服务内存观测；未上传 stdout/stderr、权重、数据或预测缓存。

Train2000 包含 H600，未用 H600 独立评分、调参或选轮。本次不读 Test1000、不执行生产推理或新增训练；原有生产资产保持不变，生产另行审批。
