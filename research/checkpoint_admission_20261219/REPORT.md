# 2026‑12‑19 | 后续检测器训练：逐轮断点审计与准入

北京时间 09:56–10:00 只读核对天选的实际 FIFO、正在运行的 worker 入口、#166–#173 冻结阶段和专项服务。没有触碰 worker、FIFO 状态、GPU 锁或真实训练。本次在 Mac 上仅做轻量 I/O 测试。

| 现场真实顺位/工作 | 核查结论 |
|---|---|
| #171（逻辑 167‑R1）Medoid RealHS，当时 running | 生产融合、缓存/SAM、验包，不训检测器。保留原包，不套训练断点门。 |
| #172（逻辑 168‑R1）Swin‑L E7→E24 | **当时 FIFO 中唯一尚未执行的真实检测器训练。** 新入口 worker 的 81–98 行有每个完整 epoch 的滚动 seal、先发布新 seal 再回收旧滚动文件、段末单立，并单验模型/优化器/随机状态和 restore。这次未重新跑 CUDA，不能用审计代替 L owner 的真实准入。其实际前序门读取 Medoid R1 的 safe release 和真实空 GPU；不是只看旧 #167 完成。 |
| #169 Terra R16 生产 | 读取已封存 LB 独立尾框，最多对缺失提示执行 SAM 前向，生成与核验包。无检测器训练。实际在逻辑 168‑R1 后：live worker 用 logical_slot、attempt_ordinal 排序。该生产脚本单独校验旧逻辑位置；恢复次序由已部署 worker 保障，没动它。 |
| #170 C4 E25/E50 | 读取旧端点、一次原生候选导出后固定评分；真实入口终态 declared trained=False；没有优化或保存新权重。 |
| #173 Clean1400 crop verifier | 冻结 DINO BF16 eval 提取 + 三类闭式 ridge 验证器 + 三个固定评分，**有轻量 CPU 拟合但非有 epoch 的 detector train**。GPU仅提取，需验封存及释放、不重复已经运行的阶段。 |
| #166 B E20 与 B E30/40/50 | 旧 #166 已是 skipped 会计终态、实际曾训练，不能推断未跑或可以恢复。旧 b50_continue.py 的真实入口在目标轮之后才调用 save_pair，不是每轮滚动；B 后续需由 owner 冻结可靠入口。截至现场核查，除 B/L 外未见已排或本轮近期批准的真实长训。 |

缓存回放（R18、P2E2 Medoid、R28、R16 Terra、R31 无头、R47等）均非检测器训练。R19‑LF A 确会在原合法 A/B 数据拟合 HGB，需逐头和逐行 ledger 封存；B 不拟合。此类无检测器多轮断点，不该套“每轮 detector checkpoint”导致误阻。只读看到的 V2 stage‑T / 冻结候选目录有各自历史终态，不是新的待训 FIFO。所有夹在检测器训练之间的 CPU/前向阶段仍须各自的持久 complete、真实退出码和释放证明。

## 新训练入口的最低准入

**此审计与合成回归不是已为 live 队列实施或全局放行。** 由各入口 owner 在自己的待执行工作区完成，实际源文件 SHA 绑定该入队任务，不重启现有 worker。

1. **实际可恢复状态**：同一文件包含 raw model、Optimizer moments/step、实际 Scheduler、Scaler 和 EMA（未用各标 disabled）、Python/NumPy/Torch CPU 及实际 CUDA/采样随机状态，数据/配置/入口/父权重指纹，已完成 epoch / optimizer 成功步 / scheduler 微批或更新时钟 / 下一 epoch 的采样起点。不能拿 ETA、loss、EMA 推理导出或新建优化器冒充。若梯度累积有未提交状态，须保留或依据原日程用可靠边界，不偷加一次 update。
2. **每完成一轮保留一个滚动完整 checkpoint**：同一目录独占临时文件，完整写入并 fsync，验证据与同一轮，原子替换 latest 后 fsync 目录；禁止就地截断写。单写者；保存失败保留旧 latest 并停止到安全边界。容量覆盖旧 latest＋新临时文件＋重要轮。不要剪掉唯一父状态或已封存里程碑。
3. **重要轮独立封存**：同盘可给已完整 inode 创建不可覆盖的 epoch 硬链，之后 latest replace 不改该 inode；也可独立写入并签收。推理 pth 不能代替 ckpt。保存 trainable 子树只有在冷启动证明固定同一个父模型、架构、冻权与实际 buffers，不遗漏可变状态且能还原完整训练时才可称可续；里程碑仍须保留完整可用权重与恢复证据。
4. **先保存、后验收与导出**：重要轮 trainer completion 要真实步数、文件 SHA、独立系统进程身份。export 只把符合前序的真实训练状态作为输入；退出码0不直接证明已训完。区分安全暂停、工程失败但有可靠状态、资源未释放和科学负结果。
5. **实际入队回归**：用实际待训练入口保存两个相邻边界，独立新进程从较新状态冷恢复，核 optimizer 状态、绝对轮/步、采样游标、组 LR和下一次真正成功的优化步。沿用已有对应真烟测，不机械重做。合成 I/O 通过不代表实际训练通过；CUDA 专有步骤若不能在 CPU 验证，应报告待核，不擅自开额外 GPU。

突然退出在里程碑硬链后/latest 替换前，旧 latest 与新完整里程碑均可能存在；恢复应以签收内容和步数选最新可验证状态，不只看 mtime。只声称已成功 fsync 的可靠边界，不承诺所有存储介质的断电故障都可恢复。

## 可执行私有材料

- python3 -B test_checkpoint_contract.py：8 个 Mac CPU 合成回归均通过（0.045 s）；覆盖滚动覆盖与保 milestone、写失败、错误 payload、模拟替换前进程骤停、里程碑禁止覆盖、合成不能冒充真实、缺 optimizer / 首个 LR 不同拒绝、已绑定输入变化拒绝。
- python3 -B checkpoint_contract.py --root <实际封存入口目录> --witness <真实热保存和冷恢复回执JSON> --task-id <实际计划任务ID>：只验真实入队计划/代码/配置/状态实际字节、恢复同一 hash、时钟、首个 LR 和真实优化一步的回执结构；本程序不调用训练、GPU或FIFO。各训练器仍由 owner 适配与验证，未声称 live 已经用此脚本。
