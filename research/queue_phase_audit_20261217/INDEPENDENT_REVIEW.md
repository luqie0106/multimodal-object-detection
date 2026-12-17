# 独立验收：队列阶段化初版

对象：`ab8a7c74370ca1ff2b60426772bf71cf80b48301`。**OWL 暂缓；Stage2 独立暂缓**。未触碰运行中任务、GPU 锁、科研数据或真实状态。以下不是线上吞吐测量，不扣 ETA。

## 复现与界限

在 Mac 隔离临时目录使用被审提交原始文件。Python 3.14.2，`python3 -B -m unittest -v test_phases test_gate test_install_gate` 原 10/10 通过；`python3 -B witness_ab8a7c7.py` 9/9 负例复现（0.019 秒，不是 9 项修复通过）。后者仅适用于此 SHA；下一版本应取相反性质做验收。只读对照天选 Stage2 recovery control SHA a2120aa63b8caf5aab441098a8fc9b8388a2c6d5101d256b9de6de92cfd0421a，K control 2a40d9fe63127354bdc62317ef66620fc8bc78801f3a69f7dfe9cdc7cbcd7cf4，K score c2e523f2a123316db034e2ee9974dc06c8b626fb614e7492a2bc6ba16263a411。只核对源代码，无真实服务故障注入。下表「合成」指异常或持久化快照模拟，不是对设备实际杀进程。

## OWL 单任务试点

|故障或检查|证据 / 后果|裁决及最小修复|
|---|---|---|
|reserve 超时、等待越过墙钟|两项合成；owl_pilot:190–223 未捕获，legacy worker 已 done，phase 永久 CPU_PENDING|阻断。交接前必须有持久、绑定输入 SHA 与真实 owner 的可恢复记录，不以看见 PID 代替；等待失败要有明确终态|
|BOOT/评分器异常、OOM、SIGKILL|合成模拟 claim 后 controller 消失，projection 仍 CPU_RUNNING；现有 BOOT 能看见正常返回的 tail，不覆盖自身消失|阻断。真实 systemd 退出路径收尾，并覆盖收尾监督器本身消失时的重建；无有效 owner 时受限复核，不重跑已认领评分或 GPU|
|交接文件 rename 前后中断|静态：GPU_READY 与交接、transport 各自原子但没有跨文件事务；253–262 只确认 service 进程，未验证接管记录|阻断。只有接管承诺已 fsync、身份和输入已复核且可重建才可推进；半写、陈旧调用、SHA 漂移均拒绝，已封存 GPU 不重跑|
|阶段终态已写、complete 未发即崩溃|合成：detached:196 直接退出，projection 为 COMPLETE，但正式回执不存在|阻断。由不可变终态重发同一回执；已有冲突内容不得重写。重建清单和正式终态一致前不报成功|
|时长 / CPU / 掉账|合成：失联后虽有 incomplete 标志，仍把旧 CPU/墙钟值当总数；kcost 漏 BOOT/调度和部分等待成本；monotonic 未绑定启动世代|阻断。预检、原 CPU、等待与评分按不重叠组累计，墙限不跨阶段重置；丢失段为 unknown，可保留实测下界。跨重启拒用旧 monotonic 续算|
|锁、CUDA、cgroup|原测试仅有临时文件 flock；135–150 在锁外核 SHA，dispatch 无外泄 FD 复核。模拟未实际覆盖 Linux 子进程继承 FD、假 owner、异常退出|阻断。锁内验完整角色、入场与退出；释放后核文件设备/inode、残留 FD、服务调用身份、子树清空、CUDA 清空，异常也校验。用隔离锁与真实 Linux systemd 验，模拟 CUDA 查询须标为模拟|
|GPU 之后的交付语义|原 worker:94,120–130 看 transport exit，pilot_status 使用 journal；合成原 10 测已覆盖互斥、重入、单 claim、二次启动拒绝|用于窄试点而非全局替换。绑定原评分器 joint_sha/matches_sha/frozen_native_sha，恢复与投影不能把 transport done 当正式成功；只换唯一未启动项，领取后不恢复旧整段|

## Stage2 → K，非 OWL 前置

K control:13–25 明确接收 COMPLETE、PARTIAL 和 ENGINEERING_STOP 及累计三项资源；score:75–82 读取主组 metrics 与 predictions。**不需要其他组的阳性，也不依赖 OWL**。以下为真实契约而非科研门。

|故障或检查|证据 / 后果|裁决及最小修复|
|---|---|---|
|已有 dispatch.result=COMPLETE 但 ACK 损坏或原 exit 不一致|合成：原 control:87 重入只读 result，gate:120 收到 0 不读回执直接通过|阻断。重入与首次同验 dispatch、真实退出、seal、资源和进程清空。回执缺失不许重跑上游|
|sidecar 来源 / 累计不闭合|合成：错误 sidecar SHA 且 GPU 多记 500 秒仍通过。当前只验区间非闭合|阻断。核两个 CPU sidecar 与 base+sidecars+当次账目，GPU 不含 CPU sidecar；时间采样允许同一调用内的明确开销，不改科学阈值|
|阶段 exit=-9 但 error=None|合成：gate:66 仍作已接受阶段；任意内部 exit1 也不等于唯一已诊断故障|阻断不一致阶段。可信 primary 独立放行要以资产角色证明，而非假定所有 exit1 都相同；原失败不改写|
|同名 K、真实消费代码不同|合成：install_gate 只核 ID 与相邻位置，错误命令仍通过|阻断。绑定 K 的真实命令与已审核消费入口，明示 PRIMARY_ONLY，记录 transport 与科研终态；不把 PARTIAL 当 COMPLETE|

原始 worker 非零退出时仍置全局 paused。局部资产放行不是已经实现了全局 DAG。安全证据不全时不越权解锁；可证明清场、但某资产不满足时应仅隔离该依赖，允许无关任务继续。原 worker、原共享锁和 Dense 均不改。回退只可在 claim 前用原锁恢复目标项，绝不整表覆盖。
