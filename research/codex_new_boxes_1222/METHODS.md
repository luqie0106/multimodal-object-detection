# 复验手册和历史依据

## 证据边界

项目基点为 [32b32aa7](https://github.com/luqie0106/multimodal-object-detection/commit/32b32aa7d376f59a027e86ee7bf5f6e414463ba6)。原合同见 [PLAN.md](PLAN.md) 和 [LANDING.md](LANDING.md)。其中「GT」这个程序键在臂名中代表 **G 的真实通道臂**，在数据说明中 GT 表示人工真值。报告用 G真、G乱、C真、C移消除歧义。各对照互不叠加。只用天选本地的现有只读权重与已准入数据，未引进新数据、模型文件、外部推理或依赖。既有资产的竞赛资格沿用项目记录，不作新的生产许可判断。

### 对照从哪些失败里来

以下均为已完成的原报告，双数按 P2E2 / P13E2 排列，单位为相对各自基准的 mAP50–95 百分点。本轮没有执行这些任务。

| 依据 | 读到的事实 | 本次采用的约束 |
|---|---|---|
| [Detic #340](https://github.com/luqie0106/multimodal-object-detection/blob/a1ad59a9df40729f80abed2efb0ecfc530ff3915/research/detic-zero-h600-20261222/REPORT.md) | 双池 +.04125 / +.03543，新场景 −.26292 / −.51626，.90 实际新增与损失 7/18、6/21 | 不重复试一般开放词汇模型，不以新增数代替净收益 |
| [OmDet #341](https://github.com/luqie0106/multimodal-object-detection/blob/4d4bfc85bd1ecff0a38688e04758402acd8f631a/research/dot62-independent-native-20261222/omdet/H600-FINAL.md) | +.09634 / +.05253，新景 −.00477 / −.18143。.85、.90、.95 各有 2、4、5 个严格机会，两池各兑现 0、1、0 个。.90 得失 11/7、5/15 | 单独量化源检测器能否独立命中这些目标 |
| [OWLv2](https://github.com/luqie0106/multimodal-object-detection/blob/789816db/research/owl-modern-h600-20261222/REPORT.md) | +.05479 / +.06764，新景 −.07564 / −.04110，.90 有 12 个严格机会、两池各新增 2 个。前三种模型均未填补 .50 严格任意类缺框 | .50 是一个观察点，不作为唯一闸门 |
| [热红外 R18](https://github.com/luqie0106/multimodal-object-detection/blob/dde2956f/research/dot_dw_retro_20261222/thermal-r18/B96_REPORT.md) | 五臂 96 景，热权重真 IR 与原 RGB .50 同类覆盖为 37 与 406，部分额外证据集中在人 | 不延长该路线，不否定全部红外表征 |
| [13 个独立端点](https://github.com/luqie0106/multimodal-object-detection/blob/f488eb42/research/h600_evidence_attribution_20261221/MMD_H600_ATTRIBUTION.md) | Sparse U3500 的 31 个 .90 严格机会仅各兑现 2 个，整体 −.12444 / −.15538。Mask V2 E5 增量 +.09361 / +.11631 | 复用 Mask 官方视觉分支，在第一次候选生成前单独改动缺失的信息 |
| [#338](https://github.com/luqie0106/multimodal-object-detection/blob/0af28f7d/research/mask-part-occlusion-20261221/MASK_338_REPORT.md) 与 [#339](https://github.com/luqie0106/multimodal-object-detection/blob/e27fe656/research/dot_astra62_depth_relation_20261221/FINAL_H600.md) | 分类困难区域抹除没有胜过等量随机对照，深度真实邻接未证实胜出 | 不再次遮挡或调深度。C 附加目标与周围的局部语义差，保留原视觉路径 |
| [F/S/T](https://github.com/luqie0106/multimodal-object-detection/blob/2fd7a8c0/research/sensor_fst_h600_20261221/MMD_SENSOR_FST_H600.md)、[中心与尺度](../../docs/MMD_independent_sensor_scale_20261221.md) 和 [无监督图割](https://github.com/luqie0106/multimodal-object-detection/blob/91f209f5/research/dot62-token-affinity-20261221/REPORT.md) | 全图 FPN 叠加 DINOv2 未稳定胜出，基于中心的读出在新景下降，token 相似不能直接转成严格召回 | V 在类别和坐标监督中显式要求相邻视觉位置预测同一目标，不做图割或加一路 FPN |
| [真实去噪回放 Q](https://github.com/luqie0106/multimodal-object-detection/blob/b987b247/research/q-e11-followup-20261222/E11_REPORT.md)、[浅层 D](https://github.com/luqie0106/multimodal-object-detection/blob/0cc1bbb1/research/dot_d_spatial_20261221/FINAL.md)、[形变 W](https://github.com/luqie0106/multimodal-object-detection/blob/dde2956f/research/dot_dw_retro_20261222/w-retro/REPORT.md) | Q E11 对等 IoU 对照 −.04246 / +.11309。D 对普通 E12 +.11479 / −.03572。W 对错相位 −.01962 / −.17667，.90 小目标原生 46/36 最终仅 8/9、4/8 | 不复用同类去噪、浅层细节或像素形变。按同一 GT 检查新旧机会和旧 TP 损失 |
| [Guided C2](../../docs/MMD_detector_round7_results_20261220.md)、[HQA](https://github.com/luqie0106/multimodal-object-detection/blob/628475ab/research/r7_oof_hqa/PROTOCOL.md)、[P3](https://github.com/luqie0106/multimodal-object-detection/blob/9b8144a9/research/r7_gap_extra_p3/README.md) | 已有外部困难实例分组、额外正位监督和独立提议分支。B700 三路折外任意类缺框仅是局部参照 | L 只在同一实例内部按冻结回归落点重分配，逐实例正位总数不动 |

外部研究只用于界定假设。[HoughNet](https://arxiv.org/abs/2007.02355) 使用近远位置的视觉证据投票。V 只用五个相对位置，同时预测几何和类别，无 HoughNet 的完整对数极坐标场。[长尾检测回归偏差](https://arxiv.org/abs/2401.15885)讨论类专属回归和共享回归的权衡，提示需要防止稀有类样本不足。G 不重新学习完整视觉回归器，只组合原来被压缩的 COCO 通道响应。[Consistent Optimization](https://arxiv.org/abs/1901.06563) 讨论训练锚点与精修框的一致性，L 增加逐实例正位数相等的约束。没有借用论文 AP 作为本项目收益估计。所谓「新」限于核对过的项目实现和实验，不主张文献首创。

## 真实路径

在天选以 Fusion 的 Python 3.10、Torch 2.7.1+cu128 执行。禁用 CUDA。项目根为 `/home/luqie/projects/mmd`，以下命令从该处运行。远端数据目录为 `/home/luqie/.local/share/mmd-q-ssd-20261221/codex-new-boxes-1222`。实际挂载 `/dev/nvme0n1p3[/MMD-Astra-Q-20261221]`，ntfs3，Windows NVMe。无 sudo、无新依赖。新增训练文件、临时目录、Numba 缓存、标准输出及错误都定向至该盘。根路径不自动创建，后续链检查挂载源，盘未挂载时停止。不要覆盖已保存产物。下面以 **新的空目录** 演示相同入口，任何重跑需另行授权。

```bash
cd /home/luqie/projects/mmd
V="$HOME/.local/share/mmd-q-ssd-20261221"
test "$(findmnt -T "$V" -no SOURCE)" = '/dev/nvme0n1p3[/MMD-Astra-Q-20261221]' || exit 91
D="$V/$NEW_UNIQUE_NAME"
umask 077
mkdir "$D" && mkdir "$D"/{tmp,src,out,cache} || exit 92
# 将该目录下的 .py 和 run.sh 置入 "$D/src"，不复制权重或数据。
P="$HOME/miniconda3/envs/fusion/bin/python"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TMPDIR="$D/tmp" NUMBA_CACHE_DIR="$D/tmp"
```

实际由用户级 systemd 管理，每个单元 Nice=19、IOSchedulingClass=idle、CPUWeight=1、CPUQuota=100%，单进程数值库单线程。提取分段分别为 0、1、2 起步长 3 至 2000，另两单元先计算 [1400,1700)、[1700,2000)，最后一个计算 [1160,1400)。已存在的完整特征跳过。首次三个单元在到达后段前后段已独立完成。启动和结束时间以天选 CST 日志为准。下列等价串行命令用于说明依赖；实际先并行无依赖项，原地复用缓存。

```bash
nice -n 19 ionice -c 3 "$P" -Bu "$D/src/extract.py" 0 2000 1
nice -n 19 ionice -c 3 "$P" -Bu "$D/src/vote.py" run
nice -n 19 ionice -c 3 /bin/bash "$D/src/run.sh" vote-review
nice -n 19 ionice -c 3 "$P" -Bu "$D/src/novel.py"
nice -n 19 ionice -c 3 /bin/bash "$D/src/run.sh" split
nice -n 19 ionice -c 3 "$P" -Bu "$D/src/region.py" prepare
nice -n 19 ionice -c 3 "$P" -Bu "$D/src/region.py" smoke
nice -n 19 ionice -c 3 /bin/bash "$D/src/run.sh" regions
nice -n 19 ionice -c 3 /bin/bash "$D/src/run.sh" landing
nice -n 19 ionice -c 3 "$P" -Bu "$D/src/predecode.py"
nice -n 19 ionice -c 3 /bin/bash "$D/src/run.sh" pool regions
```

### 可复用输入与审计边界

- 数据集以 `.e02-split/multimodal_train_70.txt` 与 `multimodal_val_30.txt`、Train1400 COCO 文件、H600 纯图像清单及项目官方 12 类顺序为准。A700/B700 继承 `runs/research/c3r-20261214a/{A,B}.json` 和既有场景分组。B700 用冻结 F/R/D 三路原始输出作背景参照，不含任何 H600 成熟池意义。B700 结果使用稳定帧顺序的 E05 算法，不叫正式 H600。
- 原始目录相对 `runs/research/`。Mask 提取依赖 `astra-profile-20261221a/source/{detector,pilot}.py`、`astra-profile-cpu-20261221a/73cbd019.pth` 和 `astra-mask-vanilla-extend-prep-20261221a/formal/E5-vanilla.pth`。官方 COCO R50-FPN V2 432 张量严格加载。提取不调用 E5。G/C 头复用 E5 分类器，不继续历史优化器，L 从未调用 E5 分类器。训练图与验证图均为独立正向 RGB，按原比例到 1024×576，RPN 256，RoIAlign 与 box head 冻结。V 的 DINOv2-S/14 只读 `dot62-sensor-fst-20261221a/cache` 的身份对齐 FP16 token，转 FP32 计算，不重跑视觉模型。原编码器见 [97a73ac3](https://github.com/luqie0106/multimodal-object-detection/blob/97a73ac3/research/sensor_scale/encode.py)。
- V 和拆分试验使用 18×32×384 输入、36×64 输出，按相邻一个原始 token 的间隔移动四方向票。边缘有效掩码相同。每个有效头同等承担分类焦点损失和偏移、对数宽高的 SmoothL1。模型只在检测时平均未筛选的稠密内容。不同目标落入同一细格时共享回归，有限的网格和上下文已有的 3×3 卷积会限制额外投票价值。三臂补充试验的 D 把语义票留在中心，几何票按 V 移动。三臂在同一个训练内折重新训练，不能用全量 V 的权重。
- G 从原 COCO 前景条件概率加权位移出发，把 80 个专家各自减去未加权均值后，通过每个 MMD 类、每个坐标不同的线性系数作修正。两臂都有类条件斜率和偏置。G乱对每个 RoI 独立乱序，跨坐标相同，跨轮固定。C 在同一提议中心和 1.5 倍矩形周围八点采样 DINOv2，中心减周围均值后层归一化。C移先在原图 token 场水平循环移半幅。它仍携带同一场景信息，不能视为无信息。C 的线性层直接加入背景加 12 类 logits，改变哪些类别原生发出检测。C 不预测新坐标。
- 各头独立参数与 AdamW 状态，FP32、无 EMA，前 35 步预热，余弦降至峰值约 10%，weight decay .01，分臂梯度裁剪 5。每步在更新前检查损失和梯度有限，首次及恢复后检查参数变化。可从轮末完整恢复，采样器使用 46 加轮号，无中途任意步恢复承诺。冻结主干由原机严格绑定的权重和只读特征提供。保留 `out/*/epoch-*.pt`、`*.json.gz`、`sealed.json`、`regions/pre`、`regions/train`、`landing/assign.pt` 和各阶段日志。分进程读回全部断点，抽样从末代权重重建候选，全部候选读回验数。独立验读指独立进程验证，不是第三方复现。
- 评分只用 `dot62-v8-initpair-20261221a/score_pair.py`、`e4-independent-set-20261219a-r2/source/e4_assets.py`、`astra-fusion-round3-b1-20261219a-source/b1.py` 与既有 E05。池回放取共享 `replay-heavy.lock`。源门限 .001、同类 NMS .70、最多 300，E05 固定一图最多 100。严格几何按已归档的 `dot62-blank-search-20261221/mature-ledger.json` 每图、GT 顺序、类别、坐标对齐。H600 的场景配对以 364 景抽 600 次。两个池共享 600 图，不具独立重复意义。补充 B700 和 V 新景的不确定性按场景成对重抽 1,000 次，仅作用于净 TP。十档顺序均为 .50 至 .95、间隔 .05。数组 `pct` 和 `delta_pp` 首列总体，其后十档，计数数组只有十档。
- 未上传私有图像、标签、候选、特征、模型或运行原始日志。首次 V 验读失败原因为历史 FST 目录抢先解析了同名 score.py，日志 `v-review.log` 原样保存。独立入口改名为 box_score.py，`v-review-r1.log` 只恢复验读和之后的步骤。

### 后续控制及执行异常

- 仅在 B700 的补充试验用 `run.sh transfer`、`run.sh direct` 和 `"$P" -Bu "$D/src/b_scene.py"`，沿用上面的 nice、ionice、环境和先后顺序。依赖已经训练并独立验读的 landing O 分类器、A700 责任表和纯 COCO 特征。该补充由 G 首次原生几何读数触发，所有 B700 对照均不使用 E5 权重。B700 配对以 290 个场景为单位，沿用场景权重函数和稳定排序，600 次重抽，逐档中心值与 E05 交叉一致。L 的净 TP 区间来自另一次 1,000 次重抽，统计量不同。
- 首次双池评价在读取任何候选合成结果前因原始依赖目录额外含有 `__pycache__` 停止。保留 `region-pool.log`。确认没有缺少的登记项后，跟随 #340/#341 的隔离做法，在研究盘按原清单建立符号链接，原脚本、许可和依赖清单使用相同字节。所有已核验路径、文件和来源检查仍由原加载器执行。日志 `region-pool-r1.log`。没有修改历史目录、删除缓存、重新训练或重新推理。冻结外部合成库的零面积警告保留在原机，未调算子。对照原 27 路密封输出核对每一张图。

### 运行位置与恢复顺序

- 只复算表格可直接使用本分支的 `evidence/`。跨场景 B700 的试验数据见 [G 补充对照](TRANSFER.md) 和 [落点监督](LANDING.md)。原机输出目录下的 `out/regions/pool` 保留每个盲输出及包含完整场景重抽结果和逐目标胜者的 NPZ，`out/vote/single` 保留投票单模对照。原机上训练头、视觉权重、提议、输入配对和候选均不应通过 Git 传输。
- G/C 冻结特征总量为 2,000 图，六个提取单元实际各处理 387、387、386、300、300、240 张，和为 2,000。主干和 RoI 仅提取一次。各单元 CPU 峰值约 1.3 至 1.4 GiB。使用已有 Fusion 解释器，全部新产物在 Windows NVMe。每臂共享主干可以省去重复执行，资源统计不能将共享开销重复记到每个头上。
- G/C 同时保留本轮 CPU 同路径 F，并读取历史 GPU F 的已存统计作核对。原 GPU F 未重新执行。因 CPU 数值与成批推理可能有差别，主比较固定用同一 CPU 前向的 F。主终点在封存全部臂后按原 600 图顺序、原 E05 评分，并核验 12 类 × 10 档与配对计算一致。场景重抽使用原评估器的权重语义，非重新训练。
- `swin_probe.py` 使用项目已有 `.r45-envs/ltdetr/bin/python`，运行前同样设置文首的环境和目录。两个命令依次为 `-Bu "$D/src/swin_probe.py" extract`、`-Bu "$D/src/swin_probe.py" evaluate`。运行依赖 `astra-codetr-swinb-frozen-20261218a/{input/official.pth,upstream,tx-pure}` 和 `astra-codetr-swinb-last-stage-10e-dual-20261218a/{code,fit/final-native.pth}`。复用该路径真实的 pack_rgb 和 CPU 原生算子。该预检为 FP32，与历史 GPU BF16 正式执行分开记录。
