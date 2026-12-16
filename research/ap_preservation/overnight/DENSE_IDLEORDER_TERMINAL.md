# Dense A700 GPU 空闲修复后的真实终态

**ENGINEERING_STOP，不是科研阴性。** 修复版实际源码 30f5a3781bea55df83ba5ad7ba6912e945a648d5。原排队记录 `…-idleorder` 未领取即取消；干净排队行 `…-idleorder-fresh` 才是唯一实际启动。天选服务于北京时间 22:43:50 接管，约 22:43:59 退出。真实 systemd 子退出码 **1**，MainPID/ControlPID 均 0；FIFO 只有调度包装成功（退出 0），不代表训练成功。

已修复的 CUDA 准入真实通过：RTX 5050 仅 12 MiB、无 compute-app，原总显存门与锁证明保持。母体正确从官方 be9c77cd… 起步，无 resume，真实初始化 model/EMA 指纹均为 fba4f7ac…，EMA 起始更新计数为 0。第一真实批到达 criterion forward hook，在 Dense `dense_train.py:283` 的纯记录 `int(t['image_id'].item())` 遇到 4 元素 Tensor；该钩子在返回 loss、反向、Optimizer/EMA 之前。**0 次更新、无首 20 步准入、无权重、无 B700 导出/评分**。第一批实际做了检测器前向，不将它算作零 GPU 活动。

固定原生 COCO dataset 以单元素张量保存 image_id，原生 Mosaic 按左上当前图、其余三格缓存图顺序拼接各 target 字段；可有重复图。原生 MixUp 只拼目标框/类别/面积，不记录 donor 的 image_id，但实际冻结本次配置 `mixup_prob=0`，不参与。纯记录的标量形状假设不成立，不涉及训练损失或采样本身。

- 两次独立子服务结束后最终 systemd CPU 1.584449+7.915369 = **9.499818 核秒**（ExecStopPost 内两个快照和 9.462515 核秒）；子服务墙 1.911882+8.507657 = **10.419539 秒**，也是两次 GPU 持锁的保守上界（没单独落锁秒数）。FIFO 包装累计 **12.671540 秒**。两次最高 RAM **3,184,316,416 B = 2.966 GiB**；落盘累计 **745,472 B**；swap 0。另有此前 13 项纯 CPU 合成测试约 0.06 核秒、0.08 秒墙钟，不冒充训练。两次历史现场均保留。
- [原始运行回执](evidence/dense-idleorder-terminal/frozen-child.json)，SHA256 **5bdf2a2979989fcfe14bd21fb05be196c3377303ec4af71047bb4866058768e1**；[真实 service](evidence/dense-idleorder-terminal/service.receipt)，SHA256 **5782b8d72be047f42290c2f511da73e8141ad59e0becd15e469b84896b8e2c6e**；[CUDA 准入](evidence/dense-idleorder-terminal/cuda-idle-order.json) · [核心异常](evidence/dense-idleorder-terminal/run.txt) · [队列/零产物](evidence/dense-idleorder-terminal/terminal-control.txt) · [原生 Mosaic/MixUp 实现证据](evidence/dense-idleorder-terminal/augmented-image-id-source.txt)。
