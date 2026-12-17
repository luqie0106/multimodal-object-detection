# Co-DINO 夜间故障隔离实装

只修改仍处于 queued/stage0 的 Co-DINO 第100项。实际读回：#96 第二视图仍运行、#98 H2、#99 QF、#100 Co-DINO、#101 NRF、#102 MTPD、#103 GD。原 worker 及所有其他任务保持原样，未重启/抢占，无新增 GPU 实跑。用户指令 `Sentinel_4750a62cb4248191820e66c7b875c623`。首轮仍仅十分钟准入，无失败自动重试、无开发集外访问、无长训和租卡。

## 真实职责与锁

原 worker 自己已具备 `gpu=true` 锁机制，但原实现对任意子服务非零会全局 pause；本任务子服务一旦在 cgroup 被 SIGKILL，自身也无法保证写终态。现在只让这一条通过原 worker 的 shared flock 启动独立外层 dispatch，外层与原 worker 都不在 Co-DINO 的内存 cgroup。内层检查外层 PID、启动时间、继承锁 FD inode，并用非阻塞独立 fd 确认原锁确实被持有，不再重复获取锁或提前关闭。systemd 独立服务 `KillMode=control-group`、`OOMPolicy=kill`、`Restart=no`，启动动态 `MemoryHigh=min(8 GiB, max−512 MiB)`、`MemoryMax=min(10 GiB, MemAvailable−2 GiB)`、swap=0，单进程取图、0 DataLoader worker，offload 配置固定最多3个，统一墙钟只算一个GPU占锁额度。10分钟包含失败和清理，外层565s开始强制收尾；驱动或内核不可回收不再启动训练或重启。

外层在 cgroup 空、同一 GPU 可查询、无 CUDA compute 残留、显存及 MemAvailable 已回复安全后，写真实工程失败码进 durable complete.json，回 worker 的成功只表示「可推进下一项」，现有 terminal_status 按真实回执显示 ENGINEERING_FAILURE，不冒充科研成功。若 cgroup 未清空，只被动保持原锁并先写明异常，不再启动或重试；已清空但设备/宿主恢复无法验证，也返回非零让原机保护队列，不自动重启。严重故障中内层没有来得及写资源回执时标明缺失，不补造。没有调用正在运行的设备，只做 CPU 真实 systemd / mock 测试。

## 实测

真实低资源 CPU 系统单元的成功、非零异常、SIGKILL、超时（含另一个子进程）、32 MiB cgroup OOM 均得到确切终止原因且 cgroup 空。控制层 CPU mock 八项覆盖成功、算子异常、CUDA OOM、cgroup OOM、SIGKILL、超时、cgroup 未清空保锁与驱动查询失败不放行；同时测试资源动态封顶和 worker 所持 fd 的真 flock（临时锁文件）。最终 CPU 断言/子服务墙钟1.39秒、CPU0.08核秒、RSS20808KiB；真实 CUDA OOM/故障仍需首次GPU运行遇到才有实机证据，不将 mock 算作 GPU 实测。

封存规格 `cd7d683d78435c23c0ac6438347ecee2ecbc4baff35040d73836b3fee6c629ab`，清单 `6fe39e1af4ed07aa977f52c33dd0a81bb2ee23b9b5f370f5544f2242fd79adb9` 逐项通过。原有规格和状态备份在 `pre-isolation-1797518790955375382`，不建议恢复夜间旧失败传播状态；若必须撤回，仅在原 control.lock 下处理这一条还未启动的队列项，不覆盖后续任务累积的 state.json。
