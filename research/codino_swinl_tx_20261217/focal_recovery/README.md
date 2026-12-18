# Co-DINO Swin-L #125：MMCV sigmoid focal 最小恢复

**仅原生 GPU 准入，不是长训批准。** 负责人 `Sentinel_cc8cbef12b48819191e2434ff00bd155`。不换 Swin-L，不动官方权重、分辨率、RPN/ATSS/ROI/query head 或数据。实机新路径 `runs/research/astra-codino-prep-20261217a/v3-focal` 指向旧 v2 的只读使用布局；旧两次执行及[真正 #125 错误与终态](previous-result.json)均保留。不是 OOM，直接异常是实际 ATSS loss 图调用的 `sigmoid_focal_loss_forward` 以前未注册；只补这对 forward/backward，未遇到的算子仍失败。

[MMCV 2.1 Python 接口](https://github.com/open-mmlab/mmcv/blob/v2.1.0/mmcv/ops/focal_loss.py) 的 autograd Function 继续掌管 reduction、均值除以 N、grad_output 和返回 dtype；仅将 [同标签 CUDA 内核](https://github.com/open-mmlab/mmcv/blob/v2.1.0/mmcv/ops/csrc/common/cuda/sigmoid_focal_loss_cuda_kernel.cuh) 的公式写入原输出 buffer。标签 C 是无权重背景（所有类为负）；可选原生权重按 target 行、不按类列；原实现对加权背景无合法索引，桥接拒绝该未定义输入。实际 MMDet 外层 sample/anchor 权重仍由原方程处理。保存 FLT_MIN 饱和保护与原 CUDA backward 公式；原已冻结的损失入口是 FP32，窄类型测试用 FP32 累积后回写原 dtype，不声称和半精度内核逐位一致。

[实机 CPU 验证](focal-cpu.json)对照了[官方数值 fixture](https://github.com/open-mmlab/mmcv/blob/v2.1.0/tests/test_ops/test_focal_loss.py)的原损失和梯度、四 dtype、三种 reduction、背景、target 行权重、极端值与真实 MMDet 外层加权。28 次前向 / 27 次反向、CUDA 未初始化，CPU 3.74 核秒 / 墙 5.73 秒 / RSS 973140 KiB。GPU 准入的成功回执仍需两个真实更新且前/后向算子计数均非零；这里没有声称 GPU 已准入。

[总预算回执](recovery-budget.json)：两次真实锁时 16.567207413+14.513887666=31.081095731 秒；剩 568.918904269 秒，维持 548 秒外环 / 543 秒子服务 / 515 秒原 probe deadline，并保留清理余量。既有 CPU 177.330475 + #125 10.475412 + 本次 CPU 3.74 =191.545887 核秒；从原 1110 余额剩918.454113核秒。沿用旧 systemd、GPU mutex、原 FIFO 和动态 RAM / swap 安全上限，不预占 GPU，不绕过就绪 V2 和其它既有任务。新 spec `astra-codino-focal-recovery-20261218a` 从原路径加载并核 [SHA256SUMS](SHA256SUMS)。未改 main、无 H600/Test1000、无生产、成功也不自动启动完整训练。

[Actual FIFO #134 engineering admission result and handoff](RESULT.md).
