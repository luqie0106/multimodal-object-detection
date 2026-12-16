# RF Full：按负责人最新指令立即取消

2026-12-16 23:48 JST 负责人 `Sentinel_f8af5a862ed881918c9b957092b9295e` 明确 **Dense 尚未通过真实准入，不启动 RF** 并要求停止正在运行的 RF。这条最新指令覆盖之前“从头开”的放行。已在同一个独立 unit 的同一个 InvocationID 上真正完成 stop，未等待 checkpoint。Dense 真失败不是 RF 启动许可；不再重启 RF，原 A700 科研 STOP 不变。

[停止／无GPU进程实机回执](evidence/cancel/owner-cancel-latest-secondary.json)记载服务原 `81bc23ba3f25410f9fb20bad7495db3c`、停止前 PID523394，停止后 MainPID/ControlPID 均 0，实际退出 1、`InterruptedError(15)`、stop CLI 返回 0；共享锁实际可获取并已放回，nvidia-smi 无计算进程。[原始终态](evidence/cancel/terminal.json)保持 `ENGINEERING_STOP` 机器标签，本回执把原因按实际记为 **OWNER_CANCELLED**，不作科研阴性。原 FIFO [行完成](evidence/cancel/fifo-terminal.json)仅代表包装终结，不能当训练成功；没有手动暂停或修改原总队列。

本次从头尝试实际 GPU 166.919 秒、CPU 239.079 核秒、墙钟 167.653 秒，内存峰约 5.607 GiB。两次取消 RF 合计 GPU 1020.378 秒（17.006 分钟）、CPU 1475.837 核秒、训练服务墙钟 1021.840 秒。没有最终权重、导出、评分或生产，也不推断潜在成绩。
