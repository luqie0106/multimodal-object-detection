# Train2000 最终生产方案（待独立审查、待负责人批准）

2026-12-14；依据主仓 `origin/main@61c9902be2af6c557bc7a896efa8d4ea2dbc60cd` 的 AGENTS 与 U1 归档、队友 `ca158d4`、天选真实配置、训练曲线和权重元数据。**这是方案，未改生产、未读取测试集、未占卡或排队。** U1 两条关闭、科研裁决 B 仅触发方案制定。

## 1. 只申请一项，备选是维持现状

**IRX-X Train2000 Final50 一次，真实 RGB+IR 训练。** 用现有 ECDet 槽，保持全链冻结。不做第二个训练、不重开 IR 机制、不追新架构。是否批准取决于负责人是否愿意花约 6 小时换取尚未量化的微小上行机会；不愿意则保留现有成绩，不安排替补耗卡。没有证据支持预测能涨 0.1 pp，更不能把它当作达到 65% 的路径。

- 真正的理由是：已有 61.7% 生产包中的 ×2 检测器仍只见过 1,400 张训练图，换为 2,000 张无需改架构，且相同骨架、相同训练长度的 RGB Full 已有实机记录。可在不改变其余强池的条件下单独检验这个槽。
- 实际反证：IRX H600 Real / Zero / Shuffle 为 57.0991 / 57.3320 / 57.3620%，G1、G3 未过。Real 在两个无 Full 历史代理同槽替换 mAP +0.0144/+0.1039 pp，AP90 却 −0.0409/−0.0111 pp。Real、Zero 均用同一 35k EMA，原单假设均 61.2%，HS 均 61.7%，原 RGB Full 槽为 61.2/61.6%。这不是两次独立复现，也不能归因给 IR。增加训练数据可能损失与现有 Full 亲本的误差多样性，甚至抹掉优势。
- 零新增 GPU 的选择是保留现有四包而非换模型；两输入之间已经实测，无依据再按榜分混合。新权重最多生成预先冻结的 Real（主）与 Zero（次）各一对结果；不通过线上结果改训练或扩展组合。

## 2. 为什么不排其他模型

| 资产 | 已验证状态与反证 | 生产裁决 |
|---|---|---|
| ECDet-X RGB、RF-DETR Medium、C4 | 三份 Train2000 成功退出，终点 EMA 分别 50,000/50,000、6,241/6,250、14,986/15,000；约 5.54/3.89/14.13 h。RF 是原 Encoder 1.5e−4、100 轮日程取 50，不是低 LR；C4 是全量 120，不是 1400 的 e100 续训。旧 P13 各单回退均仍显示 60.6%。 | 保留全部，不重复。IRX 的生产槽替代 RGB Full，不追加重复票。 |
| DEIMv2-X R34、旧 X、R38 C3 | R34 是全图 Train2000 Final100，EMA a99c8392，12,489 optimizer / 12,500 EMA，约 23 h、reserved 6,568 MiB。C3 是 1,050 整图+350 裁片的 Train1400，EMA cb8e887c，8,790/8,800，逐轮累计 15.92 h。R34 不是 C3 Full。旧 X Best93 单模高于 Final100，但 R33 续训固定槽相对 V16 −0.0736 pp。R42 未建立稳定的 C3 相对坐标优势。 | 当前共存，保留。C3 Full 粗推 22.7 h（Windows 历史比例外推，不是 Linux 实测），约四次 IRX 成本，无现强池同槽新证据优先于 IRX。 |
| LT-DETR ConvNeXt Large R45 | Train1400 b1/a16，Best 第 5,244 步、Final 6,300 步；历史 V35–38 两端追加 ×4 的 8 项 mAP 增量均正（+0.1145 至 +0.3632 pp）。已在 P13 各占 ×4。独立备用假设只到 61.2%，不否定 WBF 贡献。历史单更新中位约 30.07s，reserved 约 7,206 MiB。 | 这是主要机会成本对照。等 72 次样本曝光需 9,000 步，约 75–80 h；固定 6,300 步也约 53–56 h 且曝光降为 50.4 轮、无独立 Best 可选。旧池新增家族收益不能解释为当前同槽重训收益。暂不排。 |
| RPSB60 / RGB60 | 两条从 C3 继续的 Train1400，均 60×700=42,000；full1 是 700 步试运行，不是 Train2000。单模 55.938/55.972%；旧 RPSB×2+SAM33+Agree20 61.2% 持平，未证明靠 IR 增益。 | 按旧速度 60×1,000 约 8.9/5.4 h，仍有 C3 已见 1400 的不均等起点；当前最高配方并不靠该追加。 |
| 其余家族及失败变体 | 早期 YOLO 多视图、RT、DEIMv2-L、Route2 R6/R7/1280 Best、窗口及 D-FINE-L 等保留各自历史贡献，不把 V10 上 L1024 微正当作当前可兑现收益。ECDet Long150 单槽历史 60.2% 对 60.5%；KD-e10、Depth B 都是 61.1/61.6%，未胜本锚。 | 不重训，不把追加/更换/同分当成等价归因。只保留旧权重、缓存、回退包。 |

核查依据：主仓 docs/MMD_{Full_production_20261213,R34_final_delivery,R38_Round8_production_decision,R42_C3_family_budget,R45_production_delivery}.md；`origin/work/r45-joint-production:docs/evidence/r45_pool_20261207/REPORT.md`；TX `runs/ops/{r38-c3/train,rpsb-train-20261208}`、`/mnt/mmdtraining/r45-large-1616-01/formal/{updates.jsonl,best_record.json}`。逐轮累计和墙钟不可混同。预算并非其它模型的已审查训练配置。

## 3. 唯一待审配置：IRX-Full50

**资产。** TX 工作根 `~/projects/mmd`。复用 EdgeCrafter `d8752b75c9beaecfcdd0e5cd207bae3b6946ae23` 的 `runs/research/ecdet_x_migration_20261209/source-guarded-04/ecdetseg`，含已验证 FP32 criterion 修补；IRX 训练代码 `6941e957a4277a6b0d61a2a26bcf4bae9ce569f5`，Kiro IRStem 来源 `064fb77c`。预训练是已有 `runs/research/ecdet_x_migration_20261209/ecdet_x_o3652coco.pth`，SHA256 按原回执为 `be9c77cd4def8aadd0cc679944ba57412f363de2d44f7c6b900289e61316314c`。不使用 1400 终点续训（旧图会额外曝光 50 轮），不从 RGB Full 移植已收敛头，避免改变初始化与 LR 语义。先载入官方完整检测器可复用部分（历史 762 个非分类状态张量），12 类映射、分类和 DN 类嵌入按原初始化，重建 1024 分辨率缓存；在 optimizer/EMA 构造前安装零初始化 IRStem，fresh optimizer 空，EMA 同步原模型，seed 46。不是 12 个新头，历史新分类/DN **参数张量共 11 个**。

**数据。** 复用 `runs/ops/r34-x-full/data/train2000.json`（SHA256 `7f9e98340850ac4531e705b43e81534bb3640b3f1889d736d4d048feb08da89e`），2,000 图 / 14,417 框，官方 12 类 ID 0–11；本次用 CPU 读图头核对 `datasets/Train2000/{visible,infrared}` 按 file_name 对应且尺寸与标注一致 2,000/2,000，仅证明文件与尺寸一致，不证明像素配准。H600 全部已入训练，禁用 H600 选轮、选参和泛化评价。不得改用测试图训练。

**优化器。** 复用 `docs/evidence/r12-irx-20261213/irx_config.json` 和 TX `runs/research/irx-r12-20261213a/train/run_receipt.json:894–1527` 的实际分组；不是按顶层模块名称臆测。AdamW β=(0.9,0.999)，默认 WD=0.000125；每对组前者使用默认 WD，后者为名称含 norm、bn 或 bias，WD=0。各组相乘同一个学习率因子。

| 原组 | 实际范围 | 张量数 | base LR | 末段 LR |
|---|---|---:|---:|---:|
| 0/1 | backbone 含 backbone.projector，排除 ir_conv | 56/109 | 2.5e−6 | 1.25e−6 |
| 2/3 | 非 backbone 且非下行分类项；含 encoder、decoder、bbox、FDR | 131/229 | 5e−5 | 2.5e−5 |
| 4/5 | enc_score_head、dec_score_head、denoising_class_embed | 6/5 | 5e−4 | 2.5e−4 |
| 6 | backbone.backbone.patch_embed.convs.0.ir_conv.weight，WD=0.000125 | 1（1,296 参数） | 5e−5 | 2.5e−5 |

合计 537 个可训练张量，按身份去重，不将 Projector 提 LR。物理 b2，累积 1，2 workers，shuffle/drop_last，整除无尾组；1024²，BF16 autocast、FP32 loss/参数、GradScaler 关闭，全局裁剪 0.1，保留原生损失和写入前有限性保护。成功 optimizer.step → EMA（含浮点 buffers，d=0.9999×(1−exp(−u/1000))，u 从 1 开始）→ FlatCosine 写下一批 LR。

**时钟和选择。** 从每轮 700 变 1,000，50 轮共 50,000 次 optimizer/EMA（49,999 次非零 LR 调用，不夸大为 50,000 次非零参数更新）。保持物理 batch 不变，故不按样本数线性增 LR。若按 35,000 步硬截只剩 35 轮，样本平均曝光少 30%，且会截断原 50 轮的衰减和弱增强段；按 35 轮重新压缩也没有生产对照。选择 50×1,000，因为同源 RGB Full 已跑通该时钟，又保留 IRX 每图曝光和增强比例，而非因 50 最优。相同 warmup=2,000 由约 2.86 轮缩为 2 轮，平台期终点由 16,800 到 24,000，强增强退出 33,600 到 48,000。按实际 LR 因子求和约 28,767→41,667（+44.8%），故存在累计更新偏大、过拟合和预训练遗忘风险，不能把末期 loss 下降视为独立泛化证据；不增加轮次或提高 LR。

按零基全局步 k，首步直接用 base；其后第 k 步用 f(k−1)×base：f(k) 在 0–2,000 是 (k/2000)²，至 24,000 为 1，再按 0.75+0.25cos(π(k−24000)/24000) 衰减，48,000 起为 0.5。第二次 optimizer 调用 LR=0，Adam 时钟和 EMA 仍推进；不额外补步。`engine/solver/ec_engine.py:39–45,63–95`、`engine/optim/lr_scheduler.py:10–38,57–82`、`engine/optim/ema.py:32–74`、IRX `train_admission.py:252–270`。

**增强。** 两路图同步几何和 Mosaic，IR 复制三通道，各自 ImageNet normalize 后 StackIR；RGB 独有光度扰动 p=.5。零基 e0–23：Mosaic p=1，单元 512、旋转 10、平移 .1、缩放 .5–1.5、缓存 50，不叠 ZoomOut/IoUCrop；e24–47：无 Mosaic，启用原 ZoomOut、IoUCrop p=.8 和光度；e48–49 禁上述四种，继续水平翻转、合法化、1024 直缩和规范化。MixUp=0，无 CopyBlend。见 `engine/data/transforms/container.py:79–101` 以及 IRX `irx_data.py:23–113`。

**曲线与时钟核验。** 实读 TX 上述 IRX 和 `runs/production/train2000-20261212/ecdet-x-full50-20261212a` 的 epoch_log.jsonl。人类轮次 1/10/24/35/48/50 的 train loss 分别 58.044/23.906/22.090/20.061/19.249/17.520 与 57.257/23.403/22.013/20.064/19.053/17.392；只能排除这些点的明显发散。下表是 RGB Full 实际行、也为未来 Full 核查依据；LR 字段是**该轮结束后下一次调用值**，不是本轮均值。

| 零基 epoch | EMA 累计 | 主体下次 LR | 强增强 |
|---|---:|---:|---|
| 0、1 | 1,000、2,000 | 1.24750125e−5、4.99500125e−5 | 开 |
| 23 | 24,000 | 5e−5 | 开，最后一轮 Mosaic |
| 47 | 48,000 | 2.5000000107092064e−5 | 开 |
| 48、49 | 49,000、50,000 | 2.5e−5、2.5e−5 | 关 |

e48 第一批继承 e47 尾值，第二批及 e49 全程使用精确下限。IRX 旧训练对应 e47–49 EMA 33,600/34,300/35,000，主体下次 LR 2.5000000218555227e−5/2.5e−5/2.5e−5；两条历史路径均未重载 Best。

## 4. 实施前只做有实际后果的改动

现有两个入口单独都**不能**直跑。以下是批准后的最小适配范围，不代表已经实施。

1. 训练基于 `6941e957:research/ecdet_long_20261211/`。原 `admission_core.py:41,365–454`、`formal_loop.py:27,167–170`、`train_formal.py:348` 锁 1400/700/35000 并拒绝 H600 重叠。借用 TX `runs/production/train2000-20261212/deploy-47cbc0e/` 的 `train2000.yml`、`admission_core.py:365–385`、`formal_loop.py:167–171,222–241`、`train_formal.py:245–254` 与收尾记录，绑定 2000/1000/50000、停用 H600 选轮。保留 IRX 的 `train_formal.py:199–204,263–285,328–348` 和 `irx_data.py:102–113`；直接运行旧 RGB Full 不会装 IRStem。不要接旧 `stage.py:24–46` 的 35k 三消融评分，更不调用旧联动队列。
2. 生产新建独立运行 ID，参考 `dc87f9b2:research/irx_fixed_production/`。原 `export_test1000.py:11,43–46,74–80,120–124` 绑定旧目录、SHA、Train1400、35k；`produce.py:83–86`、`sam_agree.py:66`、`hs.py:36` 也认 35k。只更新这条新生产链的真实身份、根目录、配置、更新时钟和新 hash，不能删除权重身份检查或覆盖原产物。
3. 未来审批后、用卡前核实生效 config、清单、七组身份，CPU 校验上述时钟边界；没有批准不跑 G0。批准后 G0 随正式首批，`irx_g0.py:8–69` 核对六通道、初始 FP32 等价（原容差）、IR 零权重、非零有限梯度、IR 权重与 EMA 首次更新；计入 50k，不额外烧步。随后对照首三次 LR、首两轮、e23/47/48/49 日志；错配、非有限、OOM、静默换精度/尺寸或明显超预算则停报，不擅改超参。
4. 只恢复同一运行同一配置的原子 epoch 边界 last.pth，每 10 轮保留 checkpoint，最终只用连续 e49 的 final.pth:ema.module，禁止 Best/中途 admission。CPU 隐藏 CUDA、mmap 逐份读取两份真实 final：IRX/RGB Full 各有 raw 与 EMA 776/775 条、AdamW 状态 537/536、EMA 35k/50k、last_epoch=49、scaler={}（已禁用）、Python/NumPy/Torch CPU/CUDA/loader RNG 字段。旧 IRX 无单列调度状态，RGB Full 有 ecdet_scheduler；二者都非 EMA-only。FlatCosine 无独立可变状态，按冻结配置与绝对步重建，必须采用配置七组 base 而非 checkpoint 已衰减 LR；首批应用恢复的 optimizer LR。源码 `engine/solver/_solver.py:86–107,125–171`、IRX `train_formal.py:67–106,142–149,239–257,367–387`、`formal_loop.py:218–238`。保留 Full 的显式 scheduler 描述。最终文件状态足以描述终点，不表示能绕过已完成保护续跑或实现任意批次逐位恢复；未做真实中断重启试验。

## 5. 预算、收尾与回退

- 天选 RTX 5050 8GB 单卡。IRX 35k 实测 14,474s，RGB Full 50k 19,941s；比例外推 14,474×10/7=20,677s ≈5.74h，预留训练 5.5–6.5h；建议首两轮外推明显超 7h 时在安全边界暂停报告，不能降参硬跑。历史 allocated/reserved 峰值 IRX 4,792.8/5,206 MiB，RGB Full 4,754/5,122 MiB；预计 reserved 约 5.2–6 GiB，不是本次已测或显存保证。五份定期、last、final 共约 5.2 GiB，另留临时和候选空间。批准后才建持久化任务和申请既有 GPU 锁，不用 2080 Ti，不重启升级。
- 正常结束马上检查退出码、SHA、配置与 50k 计数，严格加载最终 EMA。没有未见 H600，默认不追加训练内评分。只有获批固定比赛生产才执行离线双输入各一次：Real 与像素黑 IR（沿用 black_ir_，不是归一化后填 0），BF16 前向、FP32 后处理、原图归一化 cxcywh、无 NMS Top300 缓存。P13-swap3 仅替换对应 IRX ×2 槽，总权重 46.5，不再加入 ECDetFull；RF Full、C4 Full 的 WBF 与原生补框、R34、C3、R45 双端和既有头不动。沿用 .001、WBF .75、质量 NMS .90 及 Top100。仅复用同图完全相同提示的 SAM2.1 证据，其余新提示各算一次，冻结 S0+.33(S2−S0)、Agree20；单假设与原 HS（λ=.03、IoU 窗 .50–.995、每图 Top100）同源。HS 资格仍以赛事正式解释为准，不自动提交。无 SW1、无调参、无人工逐框操作。
- 旧 Real/Zero 导出约 59/54s，历史整套 GPU 阶段 554s（含 SAM），CPU 融合约 146s/臂，预留 0.5–1h 核验、归档和生产；预计端到端卡上执行及收尾约 6–7.5h，不含排队和适配。建议另留 1–2h 人工适配复核、距 12/27 至少 48h 完成交付。先检查 ZIP、1,000 个唯一图像、合法类别坐标/排序与每图≤100、哈希、实际资源、提示复用量及全链退出码。新权重和大缓存留 TX，主仓仅存有效配置、配方、紧凑回执与负责人回报的榜分。没有提升就保留原方案停止，无自动第二项。
- 旧资产按 `docs/evidence/r12-irx-20261213/production/{frozen-plan,complete,online}.json` 和 TX `runs/production/irx-fixed-20261214b/` 保护：Real/Zero HS 4c40c712/1bc62cf9（61.7%），Real/Zero 21de318e/9a6f0857（61.2%），全部历史回退包不覆盖。保留 `docs/evidence/{full-production-20261213/training-completion,r12-irx-20261213/complete}.json` 为原始证据。本方案没有给任何新任务授权。
