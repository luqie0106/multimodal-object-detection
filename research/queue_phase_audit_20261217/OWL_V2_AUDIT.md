# OWLv2 单任务交接加固：已测试，未启用

本次仅改变 OWLv2 原入口的外层调度适配器。原 B700 权重、推理、评分、首32图条件、GPU20分钟/CPU30核分钟/墙30分钟、RAM与显存、候选及后端均不变。旧 worker/原共享锁/生产顺序未动，Dense不中断。Stage2 合法部分交付在独立提交，不能随 OWL 放行。

## 明确要点

- 原GPU producer继承原锁FD。候选700图报告、原生候选承诺SHA、首32身份都在持该锁的同一systemd组完成；验证子进程真实继承的设备/inode/FD及所属cgroup，producer子进程退出、组内无子进程且原NVML返回无CUDA进程后才放锁。锁释放时间与身份见 pilot-gpu-release.json；正式阶段之后必须验producer systemd确已退出才交接。没有第二个GPU分发器。
- 将等待资源和评分合并为同一独立CPU systemd尾服务，时间和CPU累计全都受原预算。原worker只在持久CPU侧接收收据的unit、实际PID、InvocationID、boot_id及原生资产SHA相符、且原dispatcher CPU结账已原子落盘后结束该运输阶段。CPU服务会核已提交的settlement再评分；旧数据库中 transport done 不是科研完成。
- GPU权重不会因交接/CPU失败自动重跑。短资源等待超过原限记 DEPENDENCY_UNMET。服务异常、实际OOM、SIGKILL等在组内清理后记FAILED（兼容科研收据 ENGINEERING_STOP）。统计未能实测的控制器CPU明确显示 unknown、观测到的值只作下界，预算不能清零用于重试。用户可读状态从 journal 出，若退出后尚未写终态则显式报告未归档的工程失败，不冒充 CPU_PENDING。
- 完整科学终态先原子写journal、后写标准 complete.json；二次ExecStopPost是幂等本地发布后备。已落终态时由同一个不可变journal重新生成字节一致的complete.json，和旧收据冲突绝不覆盖。运行时不可再套GPU和CPU重跑。若尾部负责人本身中断，重接等待原服务终结或合法原settlement（有限期），再按已验证 cgroup/lease 收尾；双收尾都被打断时可用只写回执的reconcile，不能用旧全段入口。monotonic绑定boot_id，机器重启后不自动恢复墙钟或阶段。Mac/SSH断开不影响 systemd 独立收尾。
- CPU尾组从原动态guard取得真实、时点和单位绑定的同一lease。正式CPU评分前核原生SHA、出口指数摘要与正式输出哈希绑定；实际CPU/GPU与从最初dispatcher起的墙钟绝不清零。内保留小额余量用于收尾写盘，不计作实测CPU。固定实现SHA与阶段原核收记录单独归档。只读状态脚本显示 CPU_PENDING／CPU_RUNNING／完整／部分／失败／依赖未满足及异常孤儿提示。

## 验证

1. 天选原独占worker的字节副本在合成目录通过 unittest，含独占、阶段交接、完结后重建、合法部分只放明示接受者、断点、boot_id、预算与重复声明。这个测试未改活队列，外层合成时延绝不能用作估计节省。
2. 天选实际systemd尾服务作隔离空数据故障注入：实际原guard lease，真实MemoryMax 32MiB OOM且 oom_kill 计数非零，资源等候超时与reserve异常／指令超时、评分异常、SIGKILL、错误旧PID/Invocation、交接文件原子rename前SIGKILL、终态到complete发布前SIGKILL、第一收尾处理器SIGKILL、原外层监督器SIGKILL与有限恢复。每个对完整/失败回执验证字节级可重建与冲突不覆盖，原生候选SHA不变。独立假锁用真实 /proc/locks、同cgroup、FD继承及组退出核验。未触及天选当前真实GPU锁，不声称做了真实CUDA切换；原GPU脚本的首次正式32图仍在原授权计量。
3. tests-systemd-v3.txt 为实际 TX 结果。pilot-source.json 是提交绑定，install_owl_trial.py check 是对原真实队列的只读 dry-run；它不会启用。独立验收后才能按用户明确的单项条件启用，当前不作试点节省或调整总队列ETA。

回退：尚未领取阶段、没有阶段日志/候选资产时，按原状态锁只还原 OWL 的 argv；领取后不要运行旧全段，依可验证阶段证据收尾/保留失败。操作员正常只读 pilot_status.py；若确有孤儿且原拥有者已验证退出，审批的只回执操作可携带 MMD_PILOT_MANIFEST（pilot-source.json 的SHA256）运行 owl_pilot.py reconcile。该动作不启GPU、不重新匹配，不在状态可信不足时覆写现有收据。

## 只读状态入口最终验证

修正真实入口的导入名称。终态投影现在核对 complete.json 的 phase SHA、终态、兼容结果、授权、原协议及资产身份；缺失回执和冲突回执不报成功。新增三组单测，加上天选实际 `pilot_status.py` 与 `install_owl_trial.py check` 只读验证；见 owl-status-live-v3.txt。real GPU 试点未启用。
