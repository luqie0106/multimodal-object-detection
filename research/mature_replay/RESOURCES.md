# 真实资源与复用索引

天选 CPU 独立服务，2026-12-17 北京 10:57:15–11:25:44。全程独占约束为 CPU 6 逻辑亲和、单数值线程、nice 19、idle IO、每服务 CPUQuota 100%、MemoryMax 4 GiB、MemorySwapMax=0、CUDA_VISIBLE_DEVICES 为空，三个服务按顺序运行。累计按 systemd 退出后最终数计，包括解释器启动和服务结尾；各次 ExecStopPost 原始 cgroup 数因采样早于进程自身退出，略小于下表。不是脚本打印的 wall_s（开始于模块加载后）。

| 组 | 服务 CPU 秒 | 服务墙钟秒 | 峰值 GiB | 新评分 |
|---|---:|---:|---:|---:|
| [来源与信用](service.receipt) | 676.659 | 677.442 | 2.248 | 18 个处理 + P2 对照 |
| [R23-B 与 W-only/HX](rank-hx/service.receipt) | 807.222 | 807.490 | 2.435 | 8 个处理 |
| [三项联合与 FD-share](joint/service.receipt) | 215.970 | 216.065 | 2.379 | 8 个处理 |
| 合计 | **1,699.851（28.331 核分）** | **1,700.997（28.350 分钟）** | **2.435** | **35** |

三个服务退出均为 0，GPU 为 0，swap 上限 0，无 OOM。命令级检查、历史数据清点、报告整理与 Git 上传不计入上述 systemd 实验计费。目录总量 155,712,912 字节（包含执行日志和预测，约 148.5 MiB）。见[退出与阶段计量](runtime-summary.txt)，子步骤 CPU 时间供定位开销；联合与信用各臂共享输入和机器初始化，不能把公共时间重算为每臂成本。只复用前序任务的 P13 REF、FD05-admit、K 和 E1400（P2/P13）结果，不二次收费。

- 天选根：项目下 `runs/research/mature-replay-20261217a`。此目录以及 `rank-hx`、`joint` 的 [SHA256 清单](ASSETS.sha256) 有全部评分账本、预测和源文件。每批 `*.pkl` 是候选结果，`*.npz` 含真实 AP 数组与 winner GT 匹配；原始日志、预测和标签不进 Git。
- 同目录 JSON 汇总单位为 % 或 pp，`ap` 与 `delta` 顺序为 mAP12、AP50 至 AP95、mAP10；`per_class` 为 12 类×10 档，`new/loss/old` 只含十档 IoU。复用部分见 [既有回执摘录](prior/reused.json)，其中 IRX K 的历史 `metrics` 为 0–1 比例，`comparison` 已为 pp。原始身份及序数以各脚本为准，逐项人读版见 [SCORES](SCORES.md)。
- 运行目录协议与源 SHA 分别见 [第一批](source)、[第二批](rank-hx/source)、[第三批](joint/source)。第三批对冻结内容唯一部署前补充是原协议内的精确几何键计数，不新增评分。第二批 HX 的 32 图计入正式计算且直接续用；求解器沿用历史实现，只把 30 个匹配图容器改成 250。实际实现依赖天选历史包与已验 SHA，不是裸仓可独立重建的数据集。
- 外部依赖路径均相对项目内已有 `runs/research`：`compression-20261217a/adaptation/p13`、`irx-real-k-pair-20261217a`、`irx-r12-20261213a/train/fixed_pool`、`r23-b-20261215`、`ap-hybrid-x-20261216a`、`ap-preservation-a-20261216a`、`mature-backend-20261217a`。旧控件与缓存身份见原有签名或本次源码中固定的 SHA。
