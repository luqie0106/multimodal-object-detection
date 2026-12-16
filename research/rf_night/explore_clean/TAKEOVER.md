# RF Full 从头重开：真实接管与 160 微批准入

**当前仍运行，非训练终态。** 北京时间 **2026-12-16 22:45:53**，天选独立服务 `mmd-rf2-full-exploratory-20261216b-fresh.service` 实际接管；PID 523394、InvocationID `81bc23ba3f25410f9fb20bad7495db3c`。Mac 合盖不影响天选。冻结实现 d9ee4c7，不改 A700 原科研 STOP。

## 取消和排程

- [最新负责人取消原过程](evidence/owner-cancel-for-clean-restart.json)，[实际停止/PID0](evidence/owner-cancel-service-result.json)；原 RF 实际留下 `InterruptedError(15)`，[原终态](evidence/first-terminal.json)及 [原 FIFO 回执](evidence/first-gate.json)不重写。在本次报表解释为负责人取消，不作为训练科学失败。停止前已耗 **GPU 853.459 秒、CPU 1236.758 核秒、服务 854.187 秒**，全部计入独立新跑所在总账。
- 放弃检查点接力，watcher 已结束。没有读取、恢复、发布边界权重或补完不完整的复制。从头使用原官方 seed1 初始化，同一合法 Train2000 清单、FP16、固定 50 轮/6250 边界，保留原 100 轮调度时间轴并禁用 validation 和自动导出。[真正生效的配置](evidence/F-effective_config.json)原 509 张量初始化、91→13。
- 旧 Dense 未启动即作废；[新 Dense 真实 ID 归档](evidence/dense-fresh-queue-receipt.json)；只承认新 Dense 在前的真子服务[终态回执](evidence/dense-service-receipt.txt)。Dense 为工程停止，无科学结果；原 FIFO 安全释放后才追加新 RF。本次新 RF 只从第 0 轮/第 0 微批开始，[实机独立限制](evidence/unit-start.txt)：10 GiB、无 swap、四核配额、CPU 2–5。

## 新 160 微批实际

- [新通过回执](evidence/F-admission.json)：20 累积边界、15 次有效 optimizer=EMA、loss 1.476238，参数和 EMA 均有实际变化，reserved 峰 **2504 MiB**。
- GPU 训练外推 **14,525.969 秒**，低于 **16,911 秒**可用训练时间；[CPU 门](evidence/F-core_admission.json)外推 **21,043.732 核秒**低于 **25,200 核秒**。预估完成 **12/17 02:48 左右（北京）**，要等最终 EMA/实际退出回执才确认结束。
- [预检与预算](evidence/preflight.json)每项 F 上限维持 GPU 282 分、CPU 420 核分、墙钟 310 分、RAM10/reserved4.8/盘6 GiB、禁 swap；旧 A+被取消 RF+新 F 上限之和 GPU约380.49分、CPU约564.41核分、服务约410.94分，均在历史总限。旧 RF+按 Dense 全 165 分留额+新 RF 上限合计 **461.224 GPU 分钟**，不超过负责人 8 GPU 小时。各上限是硬顶，不是已耗用量。

直到新任务真实终态只训练并校验最终权重，不读取 H600/Test1000、不导出、不跑 SAM、不生产。
