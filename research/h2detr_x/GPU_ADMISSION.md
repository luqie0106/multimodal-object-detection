# 独立 H2-X 8 分钟 GPU 准入

本轮仅验证 CUDA BF16/FP32 loss、真实更新、资源和可恢复性。Train1400 1024²，固定原 `fit.py` 训练路径、有效 batch2（micro2）、原采样种子、typed EMA。前 48 更新和独立冷续的 4 更新都计入单一 480 秒累计 GPU 锁窗口。200 步 warmup、全程 cosine 的配置作为断点语义封存；没有获批跑到全程或自动续训，未来剂量另定。

- 首个 GPU 进程完成 1–48 步，24/48 保存完整状态；CPU-only 独立读方权重安全加载 Step48、核对文件身份和训练字段；另一 GPU 进程从实际 Step48 恢复模型、AdamW、EMA、四类 RNG、LR 与采样游标并更新 49–52。末档仍由无 CUDA 进程验读。三个独立断点最多约 2.6 GB，原子发布、保留有效文件、不重试。
- 准入位置、CUDA 执行资格与实际放行由原 FIFO 唯一操作员决定；Q run token、release fence、继承 GPU 锁、独立 reviewer 身份都必须具备。独立 systemd cgroup 主存 8 GiB、零 swap、原宿主动态保护；reserved 只报告，不人工抛 CUDA OOM。
- 无 H600/Test1000、无其他模型分支。记录冷加载、首步、稳态、显存 allocated/reserved 与驱动采样、RAM/PSI。正式训练需另批准，以实测更新速度更新预算。
- `admit_runtime.py spec/precheck` 只是现行真实入口的无 CUDA 预检，不是 GPU 准入结果。`gpu` 只在当前授权任务的真 worker 和独立审查后有效，不支持命令行绕过、无恢复重试。
