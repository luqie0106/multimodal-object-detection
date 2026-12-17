# 执行记录与交接

2026-12-17。仓库基线 f6289452a72cd1396afdca45afb356f7be72dc63。所有命令在本研究目录运行，除非标明天选。实验输出只存汇总。Mac 临时原始数据位于 /private/tmp/mmd-astra1217，天选数据保留原位。未改既有模型、正式链、生产包和任务。现场已完整跑过下面的 CPU 研究，复现命令供追溯。

## 已执行的 CPU 研究

```bash
# Mac 在研究目录。保存输出时使用新目录。
D=$(mktemp -d /private/tmp/mmd-reproduce.XXXXXXXX)
sh prepare.sh "$D/src"
ssh tx 'cd ~/projects/mmd/runs && nice -n 19 ionice -c3 tar -cf - data/mmd-r11-coco/{train,val}.json val/mmd-r9b/joint-v1/truth.json.gz research/{irx-real-k-pair-20261217a,z-roi-k-mature-20261216a}/{formal.json.gz,windows.json,crops.jsonl.gz} research/irx-r12-20261213a/train/fixed_pool/{P2E2,P13E2}/predictions.json.gz research/ecdet-dense-a700-20261216a-mosaiclog/result.json research/rf2-a-to-f-20261216a-report-repair/result.json' | tar -xf - -C "$D"
ssh tx "$(cat joint.sh)" < joint.py > "$D/joint.json"
ssh tx "$(cat joint.sh) chips" < joint.py > "$D/third.json"
ssh tx "$(cat joint.sh)" < pixels.py > "$D/pixels.json"
ssh tx "$(cat ir_controls.sh)" < ir_controls.py > "$D/ir.log" 2> "$D/ir.err"
grep '^SCORE ' "$D/ir.log"
~/.conda/envs/fusion/bin/python -B scale.py "$D" > "$D/scale.json"
~/.conda/envs/fusion/bin/python -B chips.py "$D/data/mmd-r11-coco/train.json" > "$D/chips.json"
# 默认使用本分支 joint.json，先对照新跑的数值
~/.conda/envs/fusion/bin/python -B compare.py "$D" "$D/src" > "$D/compare.json"
```

- joint.py 原样调用天选 r20-lgf-20261215a/src 和 rf2-a-to-f-20261216a-report-repair/src/s_pair.py 的候选、RF 原始行配对和 WBF 算子。输入为 Dense 的 B-native.json、R20 的 R/B、D/B、RF 第二种子的 A/B。只补一个联合格，其他三格来自原回执。内存峰值约 503 MiB。compare.py 用两份历史回执逐类交叉核对 W0。训练侧网格统计直接调用 aac0974 的 assignment。
- pixels.py 固定 A/B 场景拆分，各从 PNG 随机抽 160 图，真框与同图相邻等尺寸无任何 GT 相交区域配对。24² 灰度或色度面，4×4 分格强度、梯度、局部对比与零值占比。用 A 训练无截距线性 Ridge，仅测 B。错配对照随机翻转额外传感器的正负顺序，重复 64 次取均值。这个对照不模拟真实传感器错位。并未将 Depth 解释成米。模型只在内存中存在。
- scale.py 按冻结 K 路由窗和已有的人工边排除，取原生长边在 16 至 128 模型像素的框。按预测自身所在区域决定归属，区域内删去原池预测，直接用同区域裁片检测的原始分，裁片内部 .001/NMS70，合并 Top100。无重新定标或额外投票。不同模型各用它选出的窗，不能据两种窗的差异归因 IR。GT 每一阈值按 E05 各自匹配，净数比较每个 GT 匹配的档数。chips.py 仅统计 Train1400 可生成的裁片与标签，不训练。
- ir_controls.py 只读 IRX Final50 同权重三份原生 H600 缓存。用真实旧入口 C.predict，复核每个池等距 12 图 Real 的完整有序输出，对整套 Real 缓存另用 scale.py 全量评分。每个对照独立跑全 600 图，复用原五个折外头，不重训，输出 E05。原生 WBF 对裁到零面积的历史行发出跳过警告，保留原行为。

## 已部署的独立研究目录

天选 `~/projects/mmd/runs/research/astra-dense1400-20261217a`。以原生 c34efe246a6994235a71146c901543675c0091f4 的实际 Train1400 入口为底，取 aac09748f3fa4837768bf323597157d34e1d5107 的 dense_head.py。训练只加 encoder 输出处的监督，原生 criterion hook 在非有限值检查前汇入，辅助参数分入第 5、6 组（从 1 起算），完整 model、EMA 与 optimizer 保存用于轮界恢复。独立 final-native-ema.pth 去掉训练专用参数。保留原始每轮验证以匹配历史随机数消耗，不用 Best。原生 H600 raw Top300 导出和 E05 由 train_formal.py 内置。fixed_pool.py 源于 6941e957 的真实 IRX 入口，改动见 pools.patch，对 RGB 和 Real 两个历史参照分别报差。Mac 与天选核对过四份核心脚本，train_formal.py 64c87e83、dense1400.py 5ba65b55、dense_head.py 21094b16、fixed_pool.py 320605e8。

已用天选 .r45-envs/ltdetr 的 Python，CUDA_VISIBLE_DEVICES 为空、单核、idle I/O、systemd 内存上限 2800 MiB、swap 上限 0，执行 cpu_probe.py。退出 0，cpu.log 和 cpu.err 原位保留。PyTorch 提示禁用了 CUDA autocast，符合本次 CPU FP32 测试。CPU 测的是实际模型、真实训练图、匹配损失、梯度、优化器、EMA 和去辅助键集合，未证明 GPU 训练、断点恢复或完整新权重导出。两个正式入口只核查过 --help。使用 sh prepare.sh 可以复原部署内容，需本地有这三个 Git 对象。

## 第 78 号已获授权并入队，切勿手工重复执行

下面是天选既有持久 FIFO 的阶段命令。下列命令已写入天选 FIFO，交接时排队等待。生产优先，共享锁仍由原生入口取得。新任务用唯一输出目录，stdout 和 stderr 分开，训练与评分串行。若中断只续原工作目录中完成轮界的 last.pth。已完成训练的下游错误复用相应 Final 或候选。

```bash
ROOT=$HOME/projects/mmd
JOB=$ROOT/runs/research/astra-dense1400-20261217a
# 第一阶段。正式训练在共享锁内完成原生导出。不要单独追加训练轮数。
bash "$JOB/train.sh" --output-dir "$JOB/train"
# 仅在上一步退出 0 且完成 H600 导出时执行第二阶段，使用 CPU
"$ROOT/runs/ops/r45-production-20261207/prodenv/bin/python" -Bu "$JOB/fixed_pool.py" \
  --root "$ROOT" --input-run "$JOB/train" --out "$JOB/fixed_pool" --workers 1
```

可在同入口用独立目录与 --admission-stop-after-batches 3 做小规模 GPU 准入。它产生的 admission_last.pth 不作为正式轮界。检查首批梯度、有效更新、显存，正式保留完整 35,000 步。工作目录至少预留约 8 GiB，该工作负载已获单独许可。若训练已完成但导出中断，原训练入口会拒绝覆盖 final.pth，须单独用原生导出函数读取 Final，不得重启 fresh。

## 现场排错

首次拉取小文件时列表中两项可选路径不存在，已改用正确的 RF result.json 和实际 K 源码。首次打包在子目录运行 git archive 未匹配路径，改成逐个 git show 并在空目录重建。首次查看评分帮助使用了错误相对路径，更正到 runs/ops 后通过。均未触发训练。没有用这些失败替代科研结果。
