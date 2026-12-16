# Dense A700 独立一次恢复已在原 FIFO

北京时间 **22:35:29** 原 FIFO 原子追加。真实 RF Full 仍在跑（PID 521340，独立服务原 InvocationID f2eb570472ad4f8bb9b2d4f2debf0bd7），Dense 新任务下一位 **queued**。Dense 本次子服务尚未建立、没有领取标记、没有占 GPU；不将部署或合成测试的通过当作真实训练准入。Mac/SSH 不需在线。

实际冻结实现 **30f5a3781bea55df83ba5ad7ba6912e945a648d5**，TX 部署 manifest SHA256 **fd1ef67f8775ad10ccb2c6495f904acd7c6bc482cae1bd97f9900b944bdfe492**。Linux 合成 13/13（包括真 Linux 临时文件的写 flock FD 检查），0.08 秒墙钟、0.06 核秒、零 GPU。覆盖原快照次序、授权自己、外部同 UID、同 cgroup 的 CPU worker、失效/未知身份、锁冲突、总显存门；全部保留原门。旧阻断及回执不被覆盖，不尝试第二次。见[修订机制与剩余预算](../DENSE_IDLEORDER_RECOVERY.md)、[队列/部署/测试回执](evidence/dense-idleorder-deploy/queue-and-test-receipt.txt)及[旧停止](DENSE_A700_TERMINAL.md)。

明早核收以下入口，按缺失情况区分排队、启动失败、真实准入、训练终态和正式评分：

- FIFO 原 `~/projects/mmd/runs/ops/training-queue/state.json`，只看 `ecdet-dense-a700-20261216a-idleorder` 与前序 RF。
- `systemctl --user show mmd-ecdet-dense-a700-20261216a-idleorder.service -p ActiveState -p MainPID -p Result -p ExecMainStatus`
- 新执行目录 `~/projects/mmd/runs/research/ecdet-dense-a700-20261216a-idleorder/`：`recovery-accounting.json`、`cuda-idle-order.json`、`20-step-admission.json`、`epoch_budget.jsonl`、`run.log`、`service.receipt`。完成时核 `train/run_receipt.json`、`final-native-ema.pth`、`export.json`、B700 `result.json`、`assets.json`。外层队列退出 0 不单独证明训练成功。真实工程失败即停，不自动修复或重试。
