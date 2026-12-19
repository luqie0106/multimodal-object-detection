# H · H2-DETR-X E10 → E25 冷准备（未授权 GPU）

依据 [Astra 第二轮方案 5a6b553 §6](https://github.com/luqie0106/multimodal-object-detection/blob/5a6b553c7044417ef49a14a8bfcd00b6f189847a/docs/MMD_Astra_round2_detector_20261219.md)。夜间是否批准由负责人决定；本目录没有 owner-release、授权 FIFO spec 或已启动作业。

## 真亲本与判读

- #199 已完成 E10/7,000 更新、H600 固定 id/hflip 一次及 GPU 释放，见[终态](e10-terminal.json)。完整、独立读取的 [E10 断点](e10-final-reader.json) 为 `d1b09466a0a45869d58207b8bed6b16cdfb24825b40d18a2c9e20390d52906fc`、857,406,040 字节；实际 543 个 AdamW 槽、四种 RNG、epoch10/batch0/grad_accum0，读回了 scheduler 和模型/EMA 张量。本次只读查到原 H600 600 图候选 `f9de9a8f45e710756ee25e82520d34d27f63a5696b930dea3644697763ef24f6`，没有看到已封存的同口径 X E10 单模/成熟池正式 mAP，不把它记成零、负值或已达标。无需重导任何 E10 预测。现有 M 41.25、ECDet-X Final50 56.65 是不同剂量和源域的参考。
- E10 10 次训练轮日志平均 loss 32.49→18.03，H 只增加 **10,500 次更新**（21,000 图像次）。loss 是增长辅助证据，不是 AP，也不是启动条件的替代。只有正式 E10 读数和负责人批准充足时再占卡；评价无跨池硬门槛、无 AP75/单类死门、无线上外推。
- 保持 1,024²、有效 b2、BF16 前向 / FP32 criterion 与 clip .1、原 Train1400 采样/翻转/typed EMA。恢复模型、EMA、AdamW、Python/NumPy/Torch CPU/Torch CUDA RNG 和绝对游标。第 7,001 步原 LR：骨干 2.31742e−6、其余 9.26969e−5、新头 2.78091e−4；保持 warmup 200、cosine 总 35,000、.2×底，到 17,500 只停，绝不把 E25 误设成 cosine 终点；本案不授权后 25 轮。

## 复用与退出

1. `continuation.py` 沿用已经实现真实 #199 的训练、typed EMA、原采样和每轮读验语义，另开新运行目录，不写 E10。每满 700 个成功步先独立 CUDA-hidden mmap/逐文件哈希/真训练字段检查，再原子更新 `latest.ckpt`。留最近两个已验完整轮和 E25 单独路径；只清理新运行自己拥有、已经被更新的老轮负载，永远不清理 E10。以真实轮钟及留给 H600 的 410 秒核算下一整轮；不够就停在已验轮末。父权重和科学结果无自动重跑，评估失败不会否定已保存训练。
2. `export_h600.py` 只对验证过的 E25 EMA 做一次原 600 图 FP32 id/hflip；32 张一密封，异常保留已完成块及 E25。两 GPU 服务以真实 driver/cgroup 释放隔离，既不读 Test1000，也不改变任何已在运行的队列任务。
3. `score_pair.py` 是单独 CPU 入口，不在 GPU FIFO。只用两个同评价 H600 银行，单模 id 和 id+hflip 独列；P2E2/P13E2 保留真实 REF、独立追加一源 ×2、同槽替 C3 ×4 两路对照。报告总体、置信区间/五折、场景与 per-class，不调参，不把单模升幅直接归于入池。E10 单独已有可复用正式结果时不要为交付而重复评价；若确需 E10/E25 同一次严格配对，由评分负责人在 CPU 安全窗口确认成本后运行。评分直接调用不放行：必须实际原 CPU6 预约、5 GiB 内存上限／0 swap、CPUQuota 及 25 核分保护、真实闲置且原本手动 hold、独立评分许可与原 replay 锁；不要为了评分停训练。
4. 依据 #199 实际训练 62.24 分、导出 5.14 分、持锁 67.81 分，末窗 0.5133s/update、E2–E10 单轮总耗 362.9–386.7 秒、保存/独立读验 4.82–7.81 秒。E10→E25 净训练约 90–95 分，按真实轮钟外推 91–97 分含滚动保存，另计冷启动、守卫及一遍导出。粗估完整约 100–113 GPU 分，原提案请求硬限 **135 GPU 分钟**（含一遍 H600）、另评上限 **25 CPU 核分**、增盘 **5 GiB**、主存 **8 GiB**、swap **0**。实时决定能否再开整轮，不按合成 FLOPs 或计算名义上限排期。

## 冷验证与部署边界

- 2026-12-19 横查 B #205 后，只补 H 的 checkpoint 路径归属：H 仍不扫描外层合法日志或 sidecars；首次 latest 以不覆盖的硬链接发布，后续仅可替换本次训练已独验的前一轮 inode/大小/mtime，且只可裁剪本次训练已读验的前两轮旧文件。独立 CPU 验读绑定暂存 inode 和签名，末态发现过程同样拒绝只匹配名称/体积的外来文件。复跑 3 个直接受影响回归，并新增 4 个真实本机文件系统冲突用例（7/7），不重复 E10/H600 或训练。此分支只冷修，待非作者独立复审；未改实机。
- Mac 上运行 `CUDA_VISIBLE_DEVICES='' python3 -B research/h2detr_x/e25/test_cold.py`：实际 #199 已验的 checkpoint/候选终态、绝对 step7001 学习率/采样游标核对；附独立验读否决、最新指针写失败保旧、滚动和禁止使用旧授权的实际文件操作回归。六项通过，含绝对窗和累计钟各自先到的拒绝；不冒称取得额外 TX/CUDA readback。
- Sole 在无扰、原 CPU guard 下将 `runtime.py continuation.py export_h600.py score_pair.py prepare_ready.py` 放到独立 `runs/research/astra-h2x-e10-e25-prepared-20261219a/source/`；唯一补充的真 CPU 预验是此新入口从 **实际 E10** strict 模型/AdamW/RNG/采样恢复，无前向，建议 1 核/3 GiB/45 秒/0 swap、CVD 空及实际退场。当前只是方案，不争原在跑资源、不创建服务。位置不变时命令的 Python 是 TX 原 `.r45-envs/ltdetr/bin/python`，依次接 `-Bu source/continuation.py cpu-restore`、`-Bu source/prepare_ready.py <E25准备代码完整SHA>`、`-Bu source/runtime.py precheck <ready.json的SHA>`。记录严格验读和 CUDA 未初始化；不重复训练或搬运权重。
- 实际 GPU 启动还缺：E10 正式科学判读、明确新 GPU 授权及精确窗、原宿主内存/IO资源、真 CPU 前置及独立复核。Sole 拿到授权后才可封 `owner-release.json`：用户新授权 ID、当前 `ready_sha256`、原初始 ckpt SHA、目标步 17500、获批 `gpu_seconds`（不超 8100）、`window_unix.{start,prefer,stop}`。`spec` 接 ready 和 release 文件哈希；旧 #195/#199 授权被拒。真正 GPU 还要求原 FIFO 真实行、原锁、release fence、独立 exact review 与 cgroup，任何一环不符都不能启动。**这里不生成发布单、不保存新授权、不碰 afternoon FIFO。**
