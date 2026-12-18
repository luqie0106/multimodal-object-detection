# 三族 B700 正式入口已核收；原批准实现不动

**两个不同状态。** #122 初次 D/R 补导为工程停止；D 已封存、R 运行环境误用，尚未前向。#124 只恢复 R，退出0。随后 #127 已正式入原队列，核收时在已运行的 B2-Guidance 之后，无重排/抢占；它尚不是 B700 科研结论。

- [初次 DR457 回执](evidence/admission/first-dr-terminal.json)：D 457 图/136,412 行，SHA 230af6f6b29cd2e9f151c03145d6b1c446e5b694a56f461b6ec92dcfd5139020。R 报 ModuleNotFoundError: rfdetr；原双臂 loader 的同一个 Python 指向只含 D 模型依赖的环境。保留原错误和历史账本。
- [独立原环境 CPU 验收](evidence/admission/r-only-cpu-readiness.json) 和 [R-only终态](evidence/admission/r-only-terminal.json)：改为原 NRF 已使用的独立 RF 解释器，rfdetr=1.12.1、transformers=5.20.2，继承真实同母 CPU witness 278 行。原候选/图域/精度/权重/分数公式全部不变。R 457 图/135,711 行，SHA ebc0da2c75482ff23289d041b376620505eb93026ec18f0aee6a71b8c73dfd6d；首32真实准入通过，GPU 持锁57.776秒。累计 GPU209.030秒／CPU131.143核秒／墙218.279秒，均未超过原硬限、无新训练。
- [联合只读资源证明](evidence/admission/dr-union-terminal.json)：整个共同 D/R 图域保持冻结。新只读目录按 SHA 合并两个合法产物，不重算 D，不伪造初次任务成功，不上传预测/feature/权重。
- [GPU前真实 B700 与独立 REF 核收](evidence/admission/b700-before-gpu-admission.json)：700图290场景、D/E/R 各 70,000 条合法且精确连接、五场景折 139/137/136/136/152，固定原生同类分箱置换 200,891 行。REF 用旧全 raw 独立正式得 **44.15393304671048%**，与历史完全相等。当前只是 REF 和工具身份验收，无任何实验臂训练/AP。CPU only 系统计费 **20.678 核秒／22.768 墙秒**，内存峰约1 GiB，无交换，保守计入正式总额度。
- [原 FIFO readback #127](evidence/admission/b700-queue.json)：执行 pin 用户批准的 33621f0c817b8cbc678fe3bcab7a15eb202f5b73，实际源码 manifest SHA 45ba2e9a...，冻结网络/剂量/统计/选择器从未改变。外层 binding 仅挂接新 D/R证明，原初次失败未覆盖。GPU 18分钟／CPU30核分钟／墙28分钟、主存6 GiB、reserved4 GiB、无 swap，按照原共享 GPU 锁及先运行任务顺序。
