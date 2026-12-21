# Dot Astra / R5 执行合同 · Q、W、D 独立短筛

**申请顺序为 Q → D → 条件 W。** 本文件是申请建议，没有注册、批准或启动任何 GPU 工作。先分配一个 Q-T 单元，完成评分和结果记录再做 Q-S。D、W 均重新从 E10 开始，不叠加 Q，不等待 P2-I。每项的第一参照都是相同训练量的普通 O，第二参照为下列主动对照 S。已有 [CPU 结果和逐类分析](README.md)。

## 1. 预算与准入清单

| 候选 | 最小可判断剂量 | GPU 分钟，T 单臂 / T+S | 训练 reserved 规划 GiB | CPU 核分/对，含评分预留 | 可靠磁盘/对 | 余下集成工时 |
|---|---|---:|---:|---:|---:|---:|
| Q | 每臂 E10→12，1,400 步 | 20–24 / 40–48 | 5.5–6.4 | 45–80 | 4–6 GiB | 1–2 h |
| D | 每臂 E10→12，1,400 步 | 22–28 / 44–56 | 6.0–7.5 | 55–100 | 4–6 GiB | 2–4 h |
| W | 每臂 E10→12，1,400 步 | 20–25 / 40–50 | 5.5–6.5 | 50–90 | 4–6 GiB | 1–2 h |

分钟含 H600 双视图导出，不含排队、CPU 回放及后续完整生产代理。估算依据为 [P1](https://github.com/luqie0106/multimodal-object-detection/blob/8a78e91798b11129763e54d0254831cdcfde7731/docs/evidence/dot-astra62-depth-ordinal-20261221/README.md) 同机 1,400 次更新连导出 19.14/19.32 分、导出各约 5.14 分、训练 reserved 5.39/5.40 GiB，三臂 CPU 回放 11.75 核分，RSS 2.62 GiB。D 的抽样中间量随去噪位数增加。预计每个 GPU 进程配一个数据处理核，主存预留 6–10 GiB 含独立读回，CPU 评分另排约 3–4 GiB。表中均为规划量，当前无本轮 CUDA 实测。不要把估时变成硬杀时间。

**启动前由 Dot Astra 确认：**

- [ ] 天选 `~/miniconda3/envs/fusion/bin/python`，Ubuntu，Torch 2.7.1+cu128。独立目录部署本分支脚本和一份研究入口，记录提交与实际执行路径。不要原位修改 P1、E25、其他工作目录或原队列。CPU 脚本没有 GPU 提交功能。
- [ ] **先解决存储。** 两次检查根分区仅约 1.7 GiB 可用，单个完整断点 857,406,040 字节。T/S 各留 E11、E12 已约 3.19 GiB，另有候选、临时写和重试。使用已核实的持久卷，保留其他任务余量。不要用临时内存盘保存正式断点，不清现有资产。P2 遇过落盘不一致，沿用原生写后独立加载，异常保留原件并停在最近可信步。
- [ ] 复用 Train1400 清单、原始 H2-X E10 和 O 资产，核实非商业许可与赛事预训练口径。核准 R5 单元及共享 GPU 锁后才允许 CUDA，真 batch 2，单进程。首步查梯度和参数实际变化，首 32 次成功更新计入剂量，记录 reserved、allocated、RSS、每步耗时与有效干预量。再核高 GT 数批次峰值。目标 reserved ≤7.6 GiB，超出暂停并报告。不自行更改分辨率、精度或有效批量。
- [ ] 复用已有 O，无需重训、重导。每臂独立按训练 → 断点验读 → 盲导出 → E05 → 27 路 A 双池 → 记录完成。导出失败从完整断点继续，评分失败从密封候选继续。任何臂均不使用 H600 师生信号或 Test1000。
- [ ] 若预算只够 T，报告 T−O 和 T−E10 作为配方结果，机制归因留空。只有 T 已出现跨池严重旧赢家损伤且无所针对的原生改善，才可提前停掉对应 S；有机制信号或仍需排除对照解释时完成 S。不能只报告有利臂。

## 2. 实际入口和恢复语义

天选根目录 `~/projects/mmd`，下文 R 表示 `runs/research/`。不把未知路径变成自动查找或回退。

| 资产 | 位置及本轮核对 |
|---|---|
| 原始执行库 | R 下 `astra-h2x-e10-e25-prepared-20261219a/source/continuation.py`，SHA 前缀 `d363731b7fe58040`。和 [efa67fea 对应文件](https://github.com/luqie0106/multimodal-object-detection/blob/efa67fea247e828c89b3b8e21853ee6b30f52f80/research/h2detr_x/e25/continuation.py)及同目录 export 源分别逐文件摘要一致。仅复用库函数，不启动旧 E25 任务。 |
| E10 | R 下 `astra-h2x-step52-e10-20261219a/checkpoints/epoch-10.ckpt`，`d1b09466a0a45869d58207b8bed6b16cdfb24825b40d18a2c9e20390d52906fc`。本轮已用 C.load_verified 校验、严载原模型及 543 个 AdamW 状态。 |
| 训练和权重 | `C.fit_source()` 核验部署。R 下 `astra-h2detr-prep-20261217a/v2-ema/fit.py` 为 `5bc7027cd4a4a94d…`。原生代码 pin `decdc730f7b0a711d5f36fcd1bb0b4713b73b694`，`h2detr_x.pth` 为 `131805924e34e666…`。Train1400 来自 `runs/data/mmd-r11-coco/train.json`，`c5447da8e96a149a…`，10,389 非拥挤 GT。 |
| O | R 下 `dot62-h2x-depth-ordinal-p1-20261221a/O/complete.json` 记录 E12 `ddff9823e2cbf893…`，本次实算 `O/h600/native.json.gz` 为 `54476bc29c3b0c0f9c0b94115a03212eb41e95d092b3bee97b801ed881db1081`。对应单模 55.11088%，双池 60.63419/60.66122%。 |
| 导出和评分 | 取同一 P1 目录 `ordinal.py:export` 和 `score.py:main` 的原生处理、组合和评估。仅在隔离副本替换臂键、读回路径和步号，删去 P1 特有辅助头要求。不要直接启动旧入口，不复用历史授权。E25 的 `score_pair.py` 自带 25 路参照，不能充当这里的 A。 |

**最小接法。** 在获授权的隔离续训入口内使用 [train_step.py](train_step.py)。沿用 P1 的 R5 资源检查、C.load_verified、独立保存加载、日志和导出。下列为新训练循环中的接点，不是独立启动脚本。

```python
# C = continuation, A = C.A, fit = C.fit_source()
# 原入口已恢复 model, criterion, opt, ema, dataset 和完整进度。
from train_step import detail_state, detail_checkpoint, update
detail = detail_state(model, arm, first, saved_detail) if arm.startswith("D-") else None
for n in range(first, last):
    stats = [] if n == first else None
    loss, norm = update(A, fit, model, criterion, opt, ema, dataset, arm, n, detail, stats)
    # 成功后记 n+1、耗时、峰值和首批干预量，按原边界分段。
base = C.save_checkpoint(torch, np, fit, model, opt, ema, last)
aux = detail_checkpoint(arm, last, detail) if detail is not None else None
```

- E10 起点使用原训练态模型，EMA 从同一断点对应 EMA 恢复。不得用 EMA 配上训练态优化器。恢复原 AdamW、逐组 base_lr、上一步 LR、A.lr_scale、`A.rng_set(torch,np,z['rng'])` 的 Python/NumPy/CPU/CUDA RNG、A.sampler 的 epoch、下批位置及翻转。原 seed 46，700 步一轮，warmup 200、35,000 步余弦、floor .2，沿绝对时钟。保持原 BN 策略、1024² PIL 双线性、原数据顺序、原类别顺序和监督。CUDA BF16 autocast，原 criterion 在 FP32，主梯度范数裁 .1，非有限数在 step 前停，不推进成功计数和 EMA。
- 保存原模型、优化器、调度、EMA、RNG 与采样进度。Q/W 不新增可学习状态，算法只依赖臂、当前样本和绝对步。D 同一待发布目录保存 `aux`，含臂、绝对步、独立参数、AdamW 及 EMA。首建在独立 RNG 上下文，读回同臂同步号。原生主状态结构不改。CPU 独立验读后整目录发布。约定每 700 步落完整断点，E11→E12 真实接续、比对下一批和 LR，若资源允许首 32 步同样走一次恢复。只保证恢复到已提交边界，突发中断可能丢失边界内未存进度。连续 Final，不回载 Best。
- **完整剂量**仅给通过短筛的一条路线。T/S 和 O 同时长从各自已核 E12 接续 1,400 步至 E14（相对 E10 各 2,800 步）。E14 普通端点未在所查目录见到，先查其他已封存的同轨候选，缺失再由 R5 续 O。按同一时钟，不重热身。新增三臂含导出约 Q 60–72、W 60–75、D 64–80 GPU 分钟，CPU 约 70–145 核分，另外预留 6–9 GiB 持久盘。比较同档 O、S、E10 和短筛方向。若预算更适合核完整后端，优先后端，不默认延训。

## 3. 每项的唯一处理变量

### Q-T / Q-S · 正位接受模型真实内容和偏差

[spatial.py](spatial.py) 在 `model.decoder.decoder` 的 forward pre-hook 读取去噪位之后的 300 个已分离编码器内容和未激活参考框。每行由 IoU 最大的 GT 持有，取 [.50,.95) 的候选，每个 GT 降序取至多 min(3, ceil(组数/2)) 个。将中心关于 GT 中心反射，保留宽高；原框和反射框都在画布内且归属不变才替换。先取再检查，不补位。T 取原框，S 取反射框，二者使用同一个视觉内容。按原 dn_positive_idx 映射到不同组。其余正位、所有负位、标签、注意力遮罩、主查询与匹配规则不动。前向内两臂遵循相同选择规则，训练分叉后各自的提议会改变，不承诺跨模型逐步同一候选。

首批保留正位分母、被替换数、覆盖 GT、≥.75 得失；核实 BF16 下首批两种处理对目标的 IoU 差和主输出隔离。若没有实际替换或主查询直接看到了训练目标，先修实施。推理无需挂钩。重点检验 .75–.90 的同类原生覆盖、正常查询的一对一 TP 和 AP，特别是旧流缺任意类几何的目标。另报原生候选中分数 ≥.10、能以 .50 覆盖某个同类 GT 但该 GT 已被更高分行匹配、且自身未匹配其他 GT 的重复行数，按原图视图和翻转视图分别统计。此处 .10 只用于诊断，不改评分阈值。若重复增多且造成正式旧赢家净损、没有跨类 AP 补偿，或只有 DN 训练变好而主查询未改善且两池无净值，停止。若 T 与 S 相近且都优于 O，仅保留一个短筛处理配方，不声称方向有效。

### W-T / W-S · 只在训练时改变像素密度

只在有成对预算且要检验训练增强泛化时申请 W。对每个有小目标的图，当 `(image_id + floor(n/700)) % 2 == 0` 时处理，两轮恰有一次；不满足条件完全原样。按原翻转后的归一化中心计算两轴密度，每个 1024 格的中点 t 上取 `1 + 1.2 max_i exp(−(t−c_i)²/(2×.045²))`。S 把每轴密度循环移半幅，T 原位。归一化积分得到边坐标映射；正向映射所有 GT 四边，逆向采样原画布，`align_corners=False`。类别、实例数、图像 ID 与画布边界不变。保持原推理，禁止向推理过程传标签。

核对实际处理量和大小目标代价，特别报告小目标与同图其他类别的 .50/.75 得失、原图分辨率、新景分层。T 只胜 S，或者小目标新增被其他目标损失抵消且双池同退，就关闭。若只有增大后的训练图更容易检出，普通验证图没有改善，不加第二个形变强度。

### D-T / D-S · 最后一层查询再读浅层细节

[detail.py](detail.py) 挂在第二个 stem 卷积输出与最后一层 decoder 输入。T 原 stride 4，S 同特征低通后 stride 8，使用同一图像坐标和卷积起始中心 .5 像素，边外采样复制边界。特征来源与参考框均 detach，残差保留对新参数的梯度，原主网络仍按原损失训练。32 维特征过 LayerNorm、Linear 64、SiLU、Linear 256，末层全零初始化。训练期含去噪查询，推理只有正常查询。独立 AdamW，wd .01，前 100 步线性升至 2e−4，余弦到第 1,400 步 2e−5，延长保持 2e−5；分开裁 .1，同主 EMA 系数。导出在未融合的 `model.eval()` 上严格加载主 EMA 后，创建相同 fine 开关的 Detail、严格载入辅助 EMA、移到同设备、eval 并 attach 一次，保持引用。原导出器不会自动装入支路。

先验收真联合更新、二次读回和导出确实命中新支路。比较 0.5–4 像素边差、车辆以外类别、邻近目标与 .85/.90 净得失。若 T 不胜 S 且二者都未带来相对 O 的跨类净值，或仅有汽车少数场景改善，停止。若只证实 S 有效，不把结果归给高分辨率。

## 4. 统一判读与生产边界

1. 按原 id+hflip 输出每视图至多 300 行，同源合并，分数 ≥.001，同类 NMS .70。完整 600 图密封后才读标签。执行原 E05 十二类、Top100、.50:.05:.95。单模和两套 A 分开。A 维持 L×2、B×2，原 H2×4 同槽替换，不改变其余来源、信用、NMS 和截断。P2E2 / P13E2 各 27 路，总权 42.5 / 46.5。
2. 主表列 T−O、T−S、S−O、T−E10 的总体 pp、十二类、十档及 145 新景/455 共享景组内差，逐景配对区间、最大场景贡献。单列 .50/.75/.85/.90/.95 的正式同类一对一新增/损失、双池同一 GT 交集、原生新覆盖及与最终命中的交集。按旧 E10 已命中者核对损失。原生 27 流任意类缺口与其他端点同类缺口分列。报告去灯具、去最大类后对原十二类总分的剩余贡献，不将诊断口径用于输出。
3. **突破优先级。** 以两池相对 O 均有实际净值、均值至少 +.15 pp、对 E10 仍有净值、去最大类后仍有多场景支持为优先延训条件。这是本轮资源取舍，高于 P2-I 的双池平均 +.0845 pp，没有线上换算含义。低于此档原则上不续训。若在同一跨类目标上反复补出旧原生没有的几何且损失集中在后端可能改变的阶段，可只做一次完整链核对。单模微负、单池微负、区间跨零或 AP95 下降均不单独否决。工程故障独立记录。
4. 唯一生产参照为 [#250 所用的 LB + Guided Hard](../../docs/MMD_detector_round7_results_20261220.md)，保留 C3×4，不是 A。对过关者只提一个 H600 代理合同。能构造同一 29 路父本时，父本不动，对普通 O 和所选 Final 分别固定追加 H2 双视图单票 ×2，复用原 32 维头、SAM33、Agree20、HS 与 TXT8，比较相对父本及普通追加的净值。选 ×2 是本次预先选定的独立追加剂量，不改历史配置。若实际成员不符或 H600 同身份母本不全，注明缺口，不冒充精确复现。代理含 Full 和开发过的头，不能充当独立泛化；预计额外 10–25 GPU 分钟、20–50 CPU 核分，按 SAM 提示缓存重估。
5. 只有相对父本和等剂量 O 有可解释净收益、旧赢家风险可控且资格明确，才提交一个独立生产验证申请。没有此项授权前不读 Test1000、不制包、不提交、不改 #250。不根据线上反馈改本轮研究结论。

## 5. 外部资产与复核

[竞赛说明](../../docs/COMPETITION_REQUIREMENTS.md)要求离线、不得扩充外部数据、不得用测试集训练或人工干预。三项均只续已有 Train1400 权重。核对 [H2 官方表](https://github.com/Intellindust-AI-Lab/H2-DETR)中 X 的检测权重为无额外 Objects365 档，不能把 O365 版成绩算给它。[论文第 3 节及附录](https://arxiv.org/pdf/2612.14489)还说明骨干蒸馏涉及 ImageNet-1K、COCO 和基于 DINOv3 训练的检测器教师。无 O365 指下游档位，不能据此声称上游没有其他预训练知识。[H2 许可](https://github.com/Intellindust-AI-Lab/H2-DETR/blob/main/LICENSE.md)允许非商业研究、教学、评估和微调，分发要保留许可、署名和修改说明；若涉及商业利益或奖金，使用范围需确认。该判断与比赛是否允许此类预训练分别核实。本轮未引入新外部训练图、权重或在线推理服务。

仅诊断 R 使用 torchvision COCO_V1 权重 `73cbd019…`。[代码许可](https://github.com/pytorch/vision/blob/v0.22.1/LICENSE)为 BSD-3-Clause，[权重另受数据与条款约束](https://docs.pytorch.org/vision/stable/models.html)。该权重不随分支分发，不为 R 申请生产。正式提交前由负责人沿既有预训练口径核实资产资格，仓库竞赛摘录未逐项背书。

**复核方法。** 本地在本目录执行 `python3 history.py | diff -u evidence/contributions.csv -`，需已有两个历史 Git 对象。天选运行时目录为 `~/projects/mmd`，将这些脚本置于独立目录 D。本轮 TX 临时目录为 `/tmp/mmd-spatial-1221.DTZqpm6A`，重启可失，仓库已保存聚合。以下是复现入口，已完成的实验不需要重跑。

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1
PY=~/miniconda3/envs/fusion/bin/python
# D 指向隔离脚本目录。一次仅跑所需项目。
nice -n 15 "$PY" -Bu "$D/tx_probe.py" warp
# 同一入口其余独立参数为 read、Q-T、Q-S、W-T
# 其余脚本分别为 check.py、conflict.py、detail_probe.py、side_probe.py、warp_read.py、transfer.py
```

`transfer.py` 仅在天选自己的目录独占新建 `train.private.npz`，不覆盖既有文件。其他探针输出 JSON 到标准输出。全模型 CPU 更新只用于准入，不持久化权重。本轮 Q-S 走了新 update 接点，Q-T/W-T 调相同干预和既有 exact_step。D 的实际梯度试验冻结主模型，另用合成特征做辅助状态序列化、重载和下一步一致性检查。尚未实测本轮 GPU 连续训练、整套新断点恢复、正式候选导出与 H600 AP。
