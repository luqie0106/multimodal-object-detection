# 天选夜训时限独立实查（2026-12-22，北京时间）

22:22–22:23 通过天选 systemctl --user show/cat、现役队列快照、有效命令及实际 SHA 对照；只读，未重启或停任务。

| 审计范围 | 实证及结论 |
|---|---|
| 现役 GPU R5 | PID 368962，Fusion Python；唯一 drop-in 仅重置 ExecStart 到 R5。RuntimeMaxUSec=infinity，RuntimeRandomizedExtraUSec=0，WatchdogUSec=0，Type=simple。R5 queue:392–397 Popen 后 child.wait() 无运行期限。不改动。 |
| 队列 90s、30s、5s、10s | 启动服务90s（Type=simple，不约束已经启动的训练），显式停服务后30s（KillMode=control-group），失败重启间隔5s，重启频率窗口10s。均非夜训截止，不删。 |
| 驱动、锁 | release.py:13 查询进程超时5s；R5 NVML 短时不可读或外部CUDA忙时只重采，不发工作；收尾物理 release proof、异常 fence、独立 rolling checkpoint 都保留。 |
| 夜训 N1 | #354 v3 shell 36b300c0… → formal-recovery-v3.py 19c8693c…，实际 PID582623。各臂成功更新计数；显式 operator pause、真实空间和显存检查为技术保护。复用外部 FreeAnchor train/cold 源绑定SHA，无继承规划期限；时间只统计；导出用固定图清单，沿同入口。 |
| 夜训 N2 | 尚未实际登记时核候选五件（entry 9c4c28ac…、export 7dba36fa…、lifecycle cbcd6a1e…、model 56c5f389…、smoke 27db8c1c…）；7000成功更新、真磁盘与实际显存边界、显式pause，未发现以14h或绝对时间终止；正式argv和实际worker仍待。 |
| 旧 B E20 | #175 是唯一另一个非终态，但 owner-parked；R5 对 hold digest 检查，跳它及依赖。旧 dispatch_b50_block.py:85,95–107 仍有 MMD_TRANSFER_DEADLINE 与到时 terminate/kill；旧CPU reader/scorer RuntimeMaxSec/LimitCPU和低压力门。现计划不可达，不复苏不热改；仅在未来明确恢复时换其精确 wrapper 后独验。 |
| 本机离线运行 | Linger=yes；sleep/suspend masked；无 scheduled shutdown。用户定时任务中 MMD 找到 mmd-local-health.timer，15s oneshot 与 3s探针只读状态不控制训练；nvidia-powerd/tx-monitor-xray 无运行时限。 |
| R5 cgroup | MemoryHigh=9GiB、MemoryMax=10GiB、MemorySwapMax=0、OOMPolicy=stop，是真实内存保护，不是时钟。 |

现役 SHA：queue 8fefcaa760a3e1076fabf1aa4dc66a223554c1031d650ddb61b90bd9cb665733，release 44bd423d794ca3737be5414e6af5691d3050779e778afa82fca1ff413a72c7ff，checkpoint validator 77f1259cb4bb83d2e783fd76ea8d617e390c7230d6a13ce21fad90dd25652070。覆盖仅本夜现役路径和已取证候选，历史代码另有 deadline。

基础去重：同真实 R5，两个 CPU-only transient systemd 并行向隔离状态添加同一 frozen spec，恰好一成功一重复拒绝，事前生产在前，未写 helper 收据仍可精确恢复同 spec。尚非实际 helper 的 crash-restart 全链 PASS。
