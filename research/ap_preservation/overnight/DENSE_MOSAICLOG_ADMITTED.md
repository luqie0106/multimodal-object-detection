# Dense A700 日志修复：真实前 20 步准入通过

2026-12-16 22:49:29 北京时间，原 FIFO 仅放行 Dense，天选独立服务 `mmd-ecdet-dense-a700-20261216a-mosaiclog.service` 实际接管。此前 RF 已取消并终止，未重新放行。运行源 **f5f5df608840152f8592cedc32d642743f4f203d**，部署 SHA256 **f6ebef1259fca81a9ff556e47c0c117e6acc804340ca5051995ae49ce1b39d2d**。截至 22:50:33，同一 InvocationID **9f2c519495614f6490bd9f758e5e6d0d**、PID 523880 在跑；本次只改变日志，已进入同一正式 17,500 步训练，不再从第 0 步重跑首批，也未另跑 GPU probe。

- GPU 空闲快照真实通过（12 MiB、无 compute-app），真实前 20 次 Optimizer/EMA 时钟核验通过。第 1/20 步主干 encoder、分类与辅助权重均变化；第 2 步是原配方有意的零学习率，所以没有数值变化。首批总 loss 56.8105、Dense 辅助 loss 1.0411；主路与辅助梯度均有限非零，辅助传到 encoder 权重的范数约 0.00102746。
- 20 个真实批次各 2 个增强 target，40 个 target 的 4 个来源 ID 均按原生顺序记录。覆盖为增强后实例而非唯一图片/真值：1,147/1,209 至少一个正点，1,072/1,209 至少两个；细框 122/160 和 67/160。
- 前 20 步 GPU 锁墙 14.864 秒、CPU 19.003 核秒、CUDA reserved 4.881 GiB。含原 20% 余量外推训练锁 8,540.665 秒，CPU 12,426.007 核秒，在扣除两次历史故障后的硬限内。预计北京时间约 01:12 完成训练，其后为冻结 B700 导出与评分；这是首批外推，不是终点承诺。
- [完整真实准入](evidence/dense-mosaiclog-g0/20-step-admission.json) · [CUDA 空闲门](evidence/dense-mosaiclog-g0/cuda-idle-order.json) · [真实服务与队列](evidence/dense-mosaiclog-g0/active-control.txt) · [累计扣账](evidence/dense-mosaiclog-g0/recovery-accounting.json) · [纯 CPU 张量用例](evidence/dense-mosaiclog-g0/predeployment-tests.txt)。两次独立失败保留，不修改历史结论或科学门槛。

终端位于 `~/projects/mmd/runs/research/ecdet-dense-a700-20261216a-mosaiclog/`。核收顺序以真实 `service.receipt`、`train/run_receipt.json`、`final-native-ema.pth`、`export.json`、`result.json`、`assets.json` 为准；当前无最终 AP、未批准任何 RF 自动放行。无 H600/Test1000、生产或 main 修改。
