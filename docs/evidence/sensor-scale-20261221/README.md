# 复算入口

先取[独立分支的 13 个脚本](https://github.com/luqie0106/multimodal-object-detection/tree/97a73ac39ae370092343da9d4e080b6d2c82d0fb/research/sensor_scale)，再使用天选已有的项目根、原数据和归档。脚本所在目录用独立空目录，容量预留约 2 GiB。下方 `D` 是该目录的绝对路径。运行环境禁用 CUDA，OpenCV、BLAS、PyTorch 各限一线程，单核 6、nice 19、空闲 I/O。这里不提供生产触发器。无需读测试集、重导任何历史模型或访问云端推理服务。

## 候选点实验

在项目根运行。Train1400、H600 列表是 `.e02-split/` 的冻结清单，按同一文件名从 `datasets/Train2000/{visible,infrared,depth}` 读取。只在训练和事后诊断阶段读标签。所需历史入口包括 `runs/research/astra-mask-vanilla-extend-prep-20261221a/E5`、`astra-fusion-round3-a-20261219a-r1` 及 `dot62-h600-proof-20261221a/output-r2`。逐 GT 文件限原机。

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
P=.r45-envs/ltdetr/bin/python
taskset -c 6 nice -n 19 ionice -c 3 "$P" -Bu "$D/points.py" train blind
taskset -c 6 nice -n 19 ionice -c 3 "$P" -Bu "$D/probe.py"
taskset -c 6 nice -n 19 ionice -c 3 "$P" -Bu "$D/points.py" oracle
taskset -c 6 nice -n 19 ionice -c 3 "$P" -Bu "$D/assess.py"
taskset -c 6 nice -n 19 ionice -c 3 "$P" -Bu "$D/residual.py"
```

- [result.json](result.json) 的 `size` 是给定正确类别和量化 GT 中心后，仅比较宽高、强制同中心的 IoU。`proposals` 是从真实 E5 类别和量化预测中心独立推出宽高后，每个 GT 的同类最高 IoU。两者的四列均为均值及达到 .50、.75、.90 的 GT 数，允许一个框覆盖多个目标。`source` 使用原生 E5 未量化中心和原始框。`scores_pct` 经 E05 一对一匹配，单位 %。
- P 为类别、中心和深度格式，R 为可见光灰度统计，M 为有效掩码计数，D 为深度有效原码分位数，I 为红外灰度统计，S/J 为深度/红外同图水平循环错开半幅。每个组合仅在 Train1400 拟合。S 有自身缺测，M 始终来自正确位置。错位保留行高与场景，不能视作纯随机噪声。
- `gap75/90/95` 为双 A 在 .50/.75/.90 都命中且在下一指定档都漏，`gap50` 为双 A 都漏 .50。后缀 `uncovered` 要求另 13 个端点均没有原生同类达标框，`unrecovered` 要求 13 次分别追加在两池都没有新命中。仅在双 A 都漏的分组使用事件账本。没有表示 27 路旧池原生全部缺框。`paired` 为点差与按 364 场景定义在该组实际场景中成对重抽 1,000 次的 2.5/97.5 分位。固定模型，seed 46。
- [residual.json](residual.json) 按低档原胜框单独计算中心、宽高、保持长宽比仅改面积三种真值诊断。可重叠。方向实验按 E5 自身 .50 胜框选对应点，比较 PRMD 或 PRMS 相对 PRM 的 log 几何平均边长变化与旧 A 所需变化符号。平手计 0.5。

## 整图检测实验

用 [Meta 官方模型仓库的固定版本](https://huggingface.co/facebook/dinov2-small/tree/ed25f3a31f01632728cabb09d1542f84ab7b0056) 的 config.json 和 model.safetensors，放在 `$D/donor/`。脚本严格本地读取，校验模型文件与装载结果。复用上段环境变量和 P。CPU 训练、导出与标签评分分进程进行。下列命令展示阶段，长阶段由用户级 systemd 持有。冻结特征每 20 图一片，后续只需重用已经生成的完整片。

```bash
taskset -c 6 nice -n 19 ionice -c 3 "$P" -Bu "$D/encode.py" 0 20
taskset -c 6 nice -n 19 ionice -c 3 "$P" -Bu "$D/dense.py" smoke
taskset -c 6 nice -n 19 ionice -c 3 "$P" -Bu "$D/encode.py" 20 2000
taskset -c 6 nice -n 19 ionice -c 3 "$P" -Bu "$D/dense.py" fit
taskset -c 6 nice -n 19 ionice -c 3 "$P" -Bu "$D/evaluate.py" native
taskset -c 6 nice -n 19 ionice -c 3 ~/miniconda3/envs/fusion/bin/python -Bu "$D/evaluate.py" score
```

最后一步借用已核验的 `runs/research/dot62-v8-initpair-20261221a/score_pair.py` 原始 replay、compare 和 paired，使用原依赖、共享 CPU 重放锁和已存 A 基准。锁忙时不抢占。每个读出单独追加 ×2，按 P2E2 和 P13E2 各评一次。十档向量按 .50 至 .95 排列，11 列向量首列为总体，其余十列同上。`exclusive_vs_cached_anyclass` 为旧流任意类别都无可用几何、新流有正确类几何，`and_final_gain` 是该集合与正式新增的交集。只据此不能判决哪个来源造就最终命中。无生产后端。

```bash
taskset -c 6 nice -n 19 ionice -c 3 "$P" -Bu "$D/cross.py" score
```

`cross.json` 用相同的低档正式命中、高档正式漏检条件。covered 为新流源 NMS 后至多 300 个框的覆盖数，single 为经 E05 一对一匹配后独立命中，p2_gain、p13_gain 为两个追加试验各自新增的命中，最后一列是 covered 和任一池新增的交集。class_counts 按仓库 12 类原序计数。不同分组、不同池的计数不能相加。

## 从中心重新读取原图

共用相同 `predictions.json.gz`，局部头只需训练一次。三臂使用相同的类别、点、置信度和完全相同的一份网络参数，按 mask / shift / real 的尺度截取连续区域。带标签训练不读验证序列或上轮验证结果。各臂独立解码新框与得分。先冻结再评分。

```bash
taskset -c 6 nice -n 19 ionice -c 3 "$P" -Bu "$D/zoom.py" fit
taskset -c 6 nice -n 19 ionice -c 3 "$P" -Bu "$D/zoom_score.py" native
taskset -c 6 nice -n 19 ionice -c 3 ~/miniconda3/envs/fusion/bin/python -Bu "$D/zoom_score.py" score
taskset -c 6 nice -n 19 ionice -c 3 "$P" -Bu "$D/cross.py" score local
```

两份训练日志的时间均为实际机器运行时间，重新运行不能逐秒复现。整图读出 `fit.json` 各行依次是累计成功更新、墙秒、损失向量，最后者依次是中心、偏移、共享尺寸、仅掩码、错位、原位尺寸。局部读出 `zoom-fit.json` 的 loss 行是轮次、更新数和平均训练损失。两者均为固定轮数的 CPU 筛查，没有训练恢复或多种子保证。受限内容仅留在原机临时位置，复跑需有权限读取上述原机档案。

## 其它诊断与原件

```bash
taskset -c 6 nice -n 19 ionice -c 3 "$P" -Bu "$D/centers.py"
taskset -c 6 nice -n 19 ionice -c 3 "$P" -Bu "$D/novel.py"
taskset -c 6 nice -n 19 ionice -c 3 "$P" -Bu "$D/pilot.py"
```

- [centers.json](centers.json) 的每个三元组依次是原框同类覆盖、给定真宽高保留预测中心的同类覆盖、给定真宽高保留预测中心的任意类覆盖。全部固定源 Top100。dino_only 是按给定真宽高的同类覆盖对 E5 取差。preserved_actual 表示该差集中原生同类框实际达到阈值的 GT 数，未要求同一行。
- [novel.json](novel.json) 以 E05 原匹配统计 Train1400 未覆盖的场景。hits 与 hit_scenes 分别为 .50、.75、.90 的独立匹配数和场景数。无 GT 类按 E05 为零。没有用新场景作为独立测试集调参。
- [pilot.json](pilot.json) 中的三元组为训练样本 GT 数、原 RPN（不加 GT）的 .50 和 .75 类无关几何覆盖。仅读取官方现有供体 `runs/research/astra-profile-cpu-20261221a/73cbd019.pth`。试验代码只做首对训练图片的一次更新，不能以此启动正式任务。
- 运行于天选项目根，临时工作区 `/tmp/mmdepth-dec21.smsDaSym`。重启可能清空。整图、局部评分源分别为 `score/summary.json`、`local/score/summary.json`，后者及其交叉结果在此以 zoom- 前缀区分。两次复用的评分入口 `score_pair.py` SHA-256 为 `6121ec3bc64e1363914b0412393fb01bf7b01dd65328b6055f374f3cd6313d9f`。E05、场景权重、置信度与候选合同沿用原机。不包括图像、标注、原始逐行候选、模型及生产包。
- 主要历史对照另见本地项目 `research-handoff/round8-d1-d3-h600-archive-20261221/ARCHIVE.md`、`research-handoff/round9-directed-20261221/archive-guided-hqa/ARCHIVE.md` 和天选 `runs/research/astra-r9-native-tile-rescue-20261221a/score-dual/complete.json`。H600 十三端点原始事件为 `target-events.jsonl.gz`，SHA-256 见 assess.py。

|仅在天选保存的原件|SHA-256|
|---|---|
|dense-final.pt|8ffc929040eac1fa38e375d48ec734c5213670596f25c04ce642152be90d5e98|
|predictions.json.gz|2084590f06ea404c8c99b2a63b0a0802c90c3ffa8d808a7ca34e33d2d5c42a42|
|zoom.pt|e08adf009fee420df3e7bd632b5281c4a38c79629cf7bf9d8e2c1028ca4792e3|
|zoom.json.gz|e0581caf7235fb33c39e3582a5288f756534bcc9087e731c405997634a178f78|
