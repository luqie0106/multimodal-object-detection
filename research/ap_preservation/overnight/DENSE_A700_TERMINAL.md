# ECDet-X Dense A700 夜间工程终态

**工程停止，未进入真实前 20 步；没有科研 AP 结论。** 固定执行版本 f2b52773b2659043b03e3a9933a5303d39b21532。原 FIFO 在北京时间 22:27:56 领取 Dense，天选独立服务实际启动；固定父本身份及静态支持门通过。随后原生 GPU 空闲门拒绝，子服务真实退出码 1。没有 detector 前向、optimizer/EMA 更新、任何新 checkpoint、B700 导出或评分。不得写成 Dense 监督科研阴性，也不自动重试。

## 定位

- 母对照 F_A 正式终点 SHA256 4d6a247891b5fdbb8d9916d27ef0c31b3bbe1e0b75b3602d25ef62cd5f495748；真 seed 46，旧初始化与入口锁定，17 份源/配置/既有回执哈希匹配。Dense 实际运行落盘的输入身份回执通过，不等同于尚未运行的模型初值张量和加载器实时复核。
- [锁与 idle 检查的原始行](evidence/dense-a700/guard-static.txt) 定位顺序问题：原入口先取 GPU 锁，然后读 GPU 快照；Dense 包装器在“取锁”回调内提前调用了 `torch.cuda.mem_get_info()` 和 CUDA 内存上限设置，随后才交回原生 idle 检查。快照是 RTX 5050、0% 使用、总 104 MiB、唯一计算进程为同训练 Python 路径的 PID 520999（84 MiB）。这与本进程过早创建 CUDA 上下文一致；拒绝理由是有计算进程，不是显存超过 512 MiB，也没看到另一个 GPU 训练争抢。
- 如未来另行批准，最小修复是保持原锁和原 idle 语义，在持锁且原生 idle 检查通过后、构造或运行模型前才设置 CUDA 显存上限。不隐藏 PID、不放行任何外部进程、不调大显存门、不改科学协议。本次未修改训练代码或启动第二次。

## 持久回执及资源

- 子服务 `mmd-ecdet-dense-a700-20261216a.service`，InvocationID 8dcafbbbf3284cae96e180960a208d8c；退出后 MainPID、ControlPID 均 0，cgroup 无留存。真实子进程墙钟 1.911882 秒，外层原 FIFO 领取至终态 4.066285 秒，cgroup CPU 1.565923 核秒，主存峰值 562,098,176 B（约 0.524 GiB），swap 0，落盘 208,896 B。GPU 仅短暂创建上下文，无训练或推理 GPU 步；锁占用未独立量测，不超过子服务墙钟。
- 原单位真实约束 10 GiB、无 swap、4 核 CPU 配额、3 小时 24 分 40 秒服务软边界（留关停余量）。原生训练/导出及 CPU/资源硬预算未变。日志与回执在 `~/projects/mmd/runs/research/ecdet-dense-a700-20261216a/`。
- [原训练子进程错误 JSON](evidence/dense-a700/frozen-child.json) · [持久运行日志](evidence/dense-a700/run.txt) · [真实子服务资源/退出回执](evidence/dense-a700/service.receipt) · [状态、文件存在性及 SHA](evidence/dense-a700/terminal-control.txt) · [独立编排终点](evidence/dense-a700/terminal.json)。
- 外层编排核验真实子服务已死才返回 0；这不等于训练退出 0 或科学通过。未中断或阻塞下一项独立授权。未读 H600、Test1000，未做生产或改动 main。
