# 天选持久调度审计与单任务阶段化试点

## 已上线与未上线

- 12月17日16:05:56（北京），使用原 worker 的 control.lock／原子写，把尚未开始的 Dense 三包任务移到 H4-X 后、成熟端点修复及 K-transfer 前。除该对象位置以外，无任务、阶段、预算或配置变化。原真实 worker PID 286390、Dense GPU 锁进程 PID 620428 均不变，队列未暂停。production-first-1797494756737134525.json 为读回回执；原状态整文件备份仅在天选私有路径保留，不推送。回退脚本只允许在同一 Dense 尚运行、这几项均仍未启动时按原锁反向移动，禁止用旧整份队列覆盖当前状态。
- 原动态 CPU 守护按90分钟限制退出后，以原单位、原配置启动。H4-X CPU 融合、成熟 primary 校验、K 混合八格已真实前置，原后端可按签名复用。OWLv2、M-SpecGene 的官方权重／CPU 入口已在 Dense GPU 期间完成；同期 GD／RepPoints 独立预备依各自回执。
- 新阶段化 OWLv2 仅送审，未装活队列；备份原 worker/终态读器字节副本、真实队列私有快照。Stage2 运输包装也未启用。不热拆运行中的任何链路。

## 真实阻塞与依赖

主 worker 对子命令 child.wait()，子服务再 systemd-run --wait 到 CPU 尾段完毕。多数内层确实短持 GPU 锁，但锁释放后下一项仍不被取出。原跳出非零还会全局暂停，不区分相关依赖。

|任务|GPU 依赖|CPU 前置／尾段|
|---|---|---|
|Dense1400|原50轮及最终导出，当前独占|随后 worker 执行固定双池评分，独立生产三包不读这份报告；全图高分辨率等同一 Final，已评分就复用，缺分有原配方 CPU 回退|
|H4-X|本方案 SAM，依前置候选与供体 SHA，GPU≤12min|前置融合504.699s已经封存，原入口直接复用；SAM证据落盘之后 pure CPU Agree20/HS/验包。同类旧包尾段约7秒，不是本包实测。扣除旧尝试后剩余墙钟硬限约27.85min|
|Dense三包|需 Dense1400 Final50、原RF与K的Test1000供体（已核 COMPLETE+SHA）。自己的Dense Test1000导出≤4min；CPU三臂融合后共享SAM|不依赖H4-X报告或成熟池K等科研评分，已重排。新三臂融合必须等新Dense原生候选；SAM后只是三个CPU打包/验包。总墙≤60min|
|成熟端点补导|两待补组 DCR/CMGA 250+360秒硬顶，另已封存 Q/G；各组放锁后 CPU评分仍把主worker卡在本任务|primary续核已前置；Q/G仅历史尾段可选严格场景断言失败，旧匹配账本可用，但目前没有原冻结包装接收新增Q/G专用收据，不重复跑。另现有 wrapper 把可核收合法部分结果也转为非零、使全局暂停；K本身接受已签署的PARTIAL/ENGINEERING_STOP|
|K-transfer|读取成熟端点完整/部分/工程终态、原SHA和累计开销；剩 F_A 一次K裁片导出≤175s|缓存RGB1400 K/Dense/RF混合8格已封存（743.125秒）；约16个池×臂格还未算。按旧8格推断余量约25min评分＋约3min裁片，非实测/硬保证|
|细节蒸馏、Reg-IR8、全图高分辨率、DOR、YOLOE、IR-Bag、OWL|GPU一人一锁，按原训练/导出合同|各自多已释放内部锁才CPU评分，但外层仍等待；没有可靠实测近邻则不估合并节省|
|M-SpecGene、GD、RepPoints|等各自真实入口与资产|网络/CPU前置能提前，独立于其它科研结果|

生产重排消除了三包交付等待 K-transfer 的估算约28分钟，加尚未实测的 Stage2 剩余阶段。不缩短这些实验总计算，不冒充 GPU 已实测省出时间。三包最早仍需过 Dense Final、H4-X、自己的导出/融合/SAM/验包；GPU完成不等于可发包。

## 实际锁证据、资源及 ETA

- 16:01:40 原共享锁在 Dense Python PID620428；worker持锁PID286390。GPU92%、5318/8151MiB；同时 GD/RP9 独立侧车，主机可用约9.58GiB、RAM和I/O PSI短窗均0、侧车swap0；Dense评估快照0.2244秒/图。这些是采样，不等于长期利用率。16:05:56重排后GPU锁PID仍620428。
- 原 W-only：wall871.631s、GPU-lock200.445s、融合657.235s、SAM后CPU验包6.874s。原 Hybrid X：wall1186.450s、GPU-lock262.733s、融合910.128s、SAM后验包6.863s。约26.12分钟历史前置CPU曾经位于串行路径；不可当成本次实测节省。
- 原成熟补导：wall1871.774s、GPU-lock213.034s；primary/Q/G原CPU墙秒958.460/352.527/347.740（包括可复用封存账本和失败断言，不得重复计节省）。H4-X当前合法前置实际504.699墙秒，已不会重跑。
- ETA基于 Dense 第30轮附近：训练约18:20–18:35，GPU导出和原CPU双池均完成约18:25–18:45。H4-X、提前后的Dense三包随后；当前已列范围不含新追加时，完整队列宽估翌日01:00–06:00（保守晚值按各项墙限），不是保证；错误、准入、尾段复杂度及后加项可改变。后续每项分别报最后GPU释放、CPU完、实际包可交。未启用的试点不从ETA预扣；Stage2原暂停策略出问题时终点不可定。

## 试点与回退

- 仅对无后续硬依赖的 OWLv2 外层，原推理、评分、提示、数据、资源均不动：独立systemd GPU producer、真实共享锁；700图候选原生封存、首32通过、CUDA进程退完、资产SHA验证后，提交独立持久CPU handoff。原guard准入后台CPU，不开第二个GPU dispatcher。
- CPU_PENDING／CPU_RUNNING保留真实阶段。原worker transport done 只表示交接，科学界面必须使用 pilot_status.py 或 schema 同等的一手 journal；不能产生假complete。科学结果分 COMPLETE、PARTIAL、FAILED、DEPENDENCY_UNMET。依赖默认只用COMPLETE，只有明示接受部分及具体资产时才能放行；签名失败、运行进程未清、未知退出和超额均不绕过。中断恢复只接受原phase独占 claim 或密封资产，不重跑未知计算；未测到的资源维持未知。
- 这不是全局DAG更换。现有任务仍按原队列正确执行；多个历史任务仍有真实尾段阻塞。若要全量部署或更换旧 status 口径，须在自然空窗、无在途阶段后；不重启当前worker。真正的试点运行后会留下GPU实际持锁时线及CPU完成两份证据，本次没有真实试点收益可报。
- Stage2备选与CPU尾段方案独立。目前 legacy 对 transport done + PARTIAL 归 EXECUTION_DONE_UNVERIFIED（非成功）；ENGINEERING_STOP归ENGINEERING_FAILURE。确切原科研终态照实保留，不让整个队列无故停在已合法交付的上游。未核验异常不会绕过。

## 命令与证据

- 合成测试：python3 -B -m unittest -v test_phases test_gate test_install_gate。使用原 worker 字节副本、临时锁、模拟候选和CPU后段，不占GPU，不读真实数据，不改活队列。验证真实互斥争用、CPU仍RUNNING时原worker推进下一独立GPU模拟阶段、合法部分按已声明角色、异常断点、资源单调累计、Python重入与重复保护。
- 天选只读：python3 -B install_owl_trial.py check；python3 -B pilot_status.py；python3 -B production_order.py check。
- 试点须独立核收、使用这里的状态口径后，才运行 install_owl_trial.py apply --operator-uses-pilot-status。若试点仍未领取、没有原流程或试点新资产，可同工具 rollback --operator-uses-pilot-status，原子恢复完全相同旧argv；领取以后不得恢复旧整段去重复导出。活worker不需重启。Stage2备选 install_gate.py check／apply／rollback，当前未安装。

更新：已启动有限的只读 systemd 锁观察器，覆盖 Dense→H4-X→三包后续阶段。16:13以后确认观测版本在共享锁有人持有时不调用 NVML；每10秒读取 proc 锁和原队列，锁为空才补查 NVML。空锁并不自动等于GPU空闲，只有采样前后均无锁、CUDA进程为空、利用率为零才标记。只报连续样本跨度和10秒采样分辨率，无法否定样本之间的短突发。该观察器不会拿锁、启动算力、改变队列或调整训练；16小时／4MiB硬限。首次锁样本均为 Dense PID620428，因此当前没有观察到正式交接后空窗、也没有试点实测消除量。Mac与天选均通过10项合成测试（详见两份测试回执）。
