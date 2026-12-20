# MMD 第六轮：天选封存实测证据

**用途**：在第六轮 Codex 不能通过 SSH 读取天选时，直接使用本汇报中的实测值、实验口径和原始证据索引。只读既有封存，本次不补评、不训练、不改队列。

**读法**：

- 单模是在 H600 上按对应的视图与候选口径独立评估；除非明确写作「双视图」，不要把原图或翻转分当双视图分。AP 列为百分比，pp 为百分点。
- 双池顺序固定为 **P13E2／P2E2**。除非另注明，融合结果为 CPU 离线 **S0** mAP50–95，不是 SAM／Agree20／HS 全链成绩，更不是 Test1000 榜分。只在相同亲本、槽位和候选口径内比较替换或追加的增量。
- 空白或「—」表示未找到对应正式封存，或没有到该粒度的可核验计量；不是零，也不是负结果。没有纯训练计时的场合，GPU lease、阶段耗时和墙钟各用其原标签，不相互替代。
- runs/… 均相对于天选的 MMD 仓库根目录。路径是可审计的证据索引；本汇报已嵌入关键指标，无需 SSH 才能阅读。

## H2-X E10/E25 与宽幅 W：只读实证补充

数值是 H600 E05；斜杠顺序 P13E2/P2E2，Δ 单位 pp。融合表是 S0，不是 SAM/Agree20/HS 终态、更不是榜分。空白表示未找到正式评分；候选封存不等于已评分。

| 单模／视图 | mAP50–95 | AP50 | AP75 | AP90 | AP95 | 候选口径 |
|---|---:|---:|---:|---:|---:|---|
| H2-X E10 原图 id | 54.2550 | 79.3319 | 56.6036 | 26.5845 | 11.5902 | 正式 Top100 共 59,846 行 |
| H2-X E10 单独 hflip |  |  |  |  |  | 翻转视图封存，未单独出分 |
| H2-X E10 id+hflip | **55.2363** | **80.9897** | **57.3758** | **27.0091** | **12.4730** | 正式 Top100 共 59,941 行 |
| H2-X E25 原图 id |  |  |  |  |  | 原图候选已封存，每图至多 300；无独立正式评分 |
| H2-X E25 单独 hflip |  |  |  |  |  | 翻转候选已封存，每图至多 300；无独立正式评分 |
| H2-X E25 id+hflip |  |  |  |  |  | 双视图用于下表融合，未见合并后独立单模正式评分 |
| 宽幅 W 单原图 960×1728 |  |  |  |  |  | 600 图 179,969 raw 行；原生 NMS/Top100 59,953 行 |

E10 双视图相对 id +0.9813 pp；合并原图与翻转原生候选，用 .001 底线和 NMS .70，单模再取 Top100。E25 融合同用冻结双视图/.001/NMS .70。宽幅 W 是独立的 **960×1728 Dense1400 无 replay 检测器**，7,569 步 EMA，单视图 BF16 前向、FP32 后处理；它**不是 W-only 求解器**，也不是原 1280 版 Dense1400。宽幅 W 双池按旧 ECDet 接口直接用封存 raw 候选按 .001/NMS .70 映射成熟池，不把原生 59,953 个 Top100 行当融合输入。

| 变体／父池 | 槽与权重；流数／P13、P2 总权重 | P13 / P2 mAP | 对直接父池 Δ | P13 / P2 S0 行数 |
|---|---|---:|---:|---:|
| E10 替 C3／裸 REF | C3 单槽 ×4；25／42.5、38.5 | 60.560106 / 60.602409 | +.096026 / +.225939 | 59,981 / 59,994 |
| E10 追加／裸 REF | 保留 C3，新槽 E10 ×2；26／44.5、40.5 | 60.536381 / 60.488763 | +.072301 / +.112294 | 59,959 / 59,939 |
| **A = E10 替 C3／部署谱系 LB** | C3 单槽 ×4，保留 L6/B10；27／46.5、42.5 | **60.707822 / 60.663975** | **+.184086 / +.129845** | 59,998 / 60,000 |
| E10 追加／部署谱系 LB | 该口径无独立追加分 |  |  |  |
| E25 替 C3／部署谱系 LB | C3 单槽 ×4，保留 L6/B10；27／46.5、42.5 | 60.619848 / 60.566685 | +.096112 / +.032556 | 59,992 / 59,994 |
| E25 追加／部署谱系 LB | 保留 C3、L6/B10，新槽 ×2；28／48.5、44.5 | 60.517066 / 60.627635 | −.006670 / +.093505 | 59,989 / 59,981 |
| 宽幅 W 替原 ECDet／部署谱系 LB | ECDet 单槽仍 ×2；27／46.5、42.5 | 60.364715 / 60.396775 | −.159021 / −.137354 | 59,993 / 59,994 |
| 宽幅 W 追加／部署谱系 LB | 保留 ECDet、C3、L6/B10，新槽 ×2；28／48.5、44.5 | 60.583012 / 60.542022 | +.059276 / +.007892 | 59,989 / 59,981 |

裸 REF 为 60.464079/60.376470；部署谱系 LB 为 60.523736/60.534129（裸 25 路＋L6×2＋B10×2）。E25 同槽较同池 E10 A 低 −.087974/−.097289 pp；E25 追加较 A 低 −.190755/−.036340 pp（非同槽）。E25 的裸 REF 同条件完整成对回放无正式结果；日志报告的“相对 REF”是将 LB 处理臂对比裸 REF 分数，不能当作在裸 REF 上执行的 E25 变体。

**#225 是 E10 A 的独立 Test1000 生产，不是 E25 或宽幅 W**：原 28 路、总权重 50.5，替换生产位置 20 的 C3 ×4；1000 图 FP32 id+hflip 原生导出 520.945 秒、峰值 reserved 0.7246 GiB。生产活动墙钟 1504.533 秒，GPU 租约 856.411 秒（det 529.993 + SAM 326.418）；验包 1000 TXT、100000 行，ZIP SHA 3437549724e3e3c676f1ead6a1a8de6dbc5eb198cbe51d278552da575c638f89。核查仅涵盖实际落盘记录，不据此声明有效榜单成绩。

### 训练与推理耗时、显存、断点

| 端点 | 步数；训练与总计 | H600 原生推理/封存计时 | CUDA 峰值 allocated / reserved |
|---|---|---|---|
| E10 | step52 → 7000，本次 6948 更新；训练墙钟 3734.379 s；整个租约 4068.750 s（含导出） | 600 图 FP32 id+hflip 合计 308.480 s | 训练 4.6644/5.4316 GiB；导出 0.5728/0.7246 GiB |
| E25 | E10→E12 新增 1400 步，训练 765.863 s、GPU 779.798 s；E12 8400→17500 新增 9100 步，训练 4873.683 s、含导出 GPU 5210.297 s。E10→E25 两段训练累计 5639.546 s、GPU 累计 5990.095 s，不是又训 17,500 步 | 600 图 FP32 id+hflip 合计 309.918 s | E12→E25 训练 4.6644/5.4316 GiB；导出 0.5728/0.7246 GiB |
| 宽幅 W | 7569/7569；逐步计时总 2800.748 s，训练 systemd 墙钟 2842.607 s（含初始化/保存），单次 fit+export GPU 2933.971 s；含前次消耗 42.456 s 共 2976.427 s | 600 图单视图 EMA 960×1728，export systemd 墙钟 72.427 s（含初始化/写封存） | 训练 allocated 未记录 / reserved **4.0566 GiB**；导出 allocated 未记录 / reserved **0.7480 GiB**；journal 的 5.8G/3.5G 是主存，不是显存 |

可重用路径均相对天选项目根；已核实存在、文件大小与原封存记录，未在本轮加载大权重：

- H2-X E10：runs/research/astra-h2x-step52-e10-20261219a/checkpoints/epoch-10.ckpt (857,406,040 B), SHA d1b09466a0a45869d58207b8bed6b16cdfb24825b40d18a2c9e20390d52906fc；已封存 CPU readback 985d6e70b81dfbf29a400bd49a7eac3ed1ee9f81f67b10c9acc132d1badef715；同目录 h600/native.json.gz SHA f9de9a8f45e710756ee25e82520d34d27f63a5696b930dea3644697763ef24f6。
- H2-X E25：runs/research/astra-h2x-e10-e25-prepared-20261219a-boundary-r1/checkpoints/epoch-25.ckpt (857,406,040 B), SHA bc41be0d147dbc6bcd34afe9c8165cf68cf330996d6485f0952c4f09b7b7df42；已封存 CPU readback add7e6d0c3dc3f2f92b347d259e28d3425e7be23941119fef4695ef9f89dfc5f；同目录 h600/native.json.gz SHA 448e6d161646f61fc4cb2b78608c4187fc9db4d1f8798de110989171a0489104。
- 宽幅 W：runs/research/astra-dense1400-wide-960x1728-7569-20261219a-boundary-r2/result/checkpoints/step-07569-56844267d17e41518c475eb4b390c4dd.pth (799,949,954 B), SHA 63a5c8347e4d44b97de8df31918ce14befb4ec9fa27a7cf05dfdbd006b02fa1c；CPU 读回含 536 个 Adam 状态，CUDA 未初始化；已严格加载 7,569 步 EMA 导出。候选 result/h600/native_candidates.json.gz SHA 39c9eb95d334777c58c61aaf8b68436ccc8b9887db46c6f070fba653e5349ef2。

### 精确证据锚

- runs/research/astra-h2x-e10-score-20261219a/out/metrics.json → 77c4f27058b5922f0207a4bb007761ad1b1badb492969c7dae6a7864fceb9dfd
- runs/research/astra-fusion-round3-a-20261219a-r1/complete.json → 719d331f232ac22b805c1290af2a6a532950c284b6f0871683655c30adc848eb
- runs/research/astra-detector-replay-h-e25-20261220a/complete.json → 9140642c3eef51383c0f0d580edbd86fada97fc9926051a03e2343ed5b009a90
- runs/research/astra-detector-replay-wide-w-20261220a/complete.json → 5d7df42a765e1812cc131acdfe0396fe14c6163c6120b1564b4245bb4efc41e4
- E10 上述端点目录 gpu-terminal.json → 05ad5b83cc4744663eee6207515b1284be1f12653893c7a53496ddcdbd36e74a；h600/native.receipt.json → 5de1f64e904a0527df5b6ca40bac84ed47509033d243367dc0961ccbad57de49。
- E25 上述端点目录 gpu-terminal.json → f25ef3a86e4789ba143f9af01695b40cbaf3e8123a7bfe3901855de2ff3623cb；h600/native.receipt.json → d047f775754d608f5d815560b54044a3a5ac49ef2fc3f368e9dd5b1efae763eb。E12 边界段 runs/research/astra-h2x-e10-e25-prepared-20261219a/gpu-terminal.json → 726a664ba8f07eeaf6f51cb1d1e78723eaac62f3d6e8d194de5300854723303f。
- 宽幅 W 上述端点目录 gpu-terminal.json → ef43802ccf17352794e961c43d59b85f99f9536667878dcc884c04f0d08ed386；result/fit-terminal.json → d8cb9c78be1ac365332f2f514caf93e833dd555faf11edcb277dfd58dcf3e130；result/h600/seal.json → b59540868d05819d9edf24ae8039d5d7f40a6f6f61342a663214cc2cd02048a1；result/updates-from-00000-56844267d17e41518c475eb4b390c4dd.jsonl → e1138dcb873c4bddf934cc31a8049ef11593399cb73ee65590e2b769b00fa6c9；fit/export 墙钟来自对应同名 systemd 服务 journal 终态。
- runs/production/astra-a-h2x-e10-c3-test1000-20261220a/complete.json → 9c335caa05b55ed6fee6377412508677dfe15e532419750cf0bafb8ad2f9d582；同目录 native-receipt.json → bf0380a0d4ae7b286e17bbaef5aa27aa6502a306ea5b89bf8801930d15cc689a。

附：融合 mAP/AP50/AP75/AP90/AP95。A P13 60.707822/85.433160/66.501024/28.856890/9.962567、P2 60.663975/85.509348/65.714870/29.257028/9.968814。E25 替槽 P13 60.619848/85.307629/66.054086/28.861967/9.879039、P2 60.566685/85.362346/65.567436/29.133175/9.945855；E25 追加 P13 60.517066/85.153034/65.992398/28.727287/9.982349、P2 60.627635/85.328031/65.473622/29.017171/9.988675。宽幅 W 替槽 P13 60.364715/85.076943/65.840755/28.430058/9.904492、P2 60.396775/85.249061/65.195286/28.796793/9.785707；追加 P13 60.583012/85.267970/66.434333/28.786641/9.925450、P2 60.542022/85.343143/65.943005/29.018671/9.735305。

## Swin-L／Swin-L-R：E6、E8、E11

仅核对已有 TX 封存资产。H600 单模 E05 与成熟双池 S0 是不同口径；S0 为 SAM／Agree20／HS 前，不是 Test1000 或榜分。表内分数均为百分数，增量为百分点（pp）。

### 1. 独立 H600 单模 E05

| 端点／导出臂 | mAP50–95 | AP50 | AP75 | AP90 | AP95 |
|---|---:|---:|---:|---:|---:|
| Swin-L E6 NATIVE（旧生产 L 来源） | 31.628806 | 52.692234 | 31.250290 | 10.863447 | 3.054386 |
| Swin-L E6 FULL（同权重，FP32 框几何路径） | 34.419134 | 54.410151 | 34.363806 | 14.404638 | 4.716756 |
| Swin-L E6 OFFSET（同权重，Soft-NMS 边界转 FP32） | 32.061216 | 53.340363 | 31.603685 | 10.842868 | 3.051519 |
| Swin-L E6 ATSS（共享实际 encoder 特征的独立头） | 35.104229 | 55.092595 | 35.747717 | 13.035399 | 4.213823 |
| Swin-L E6 ROI（共享实际 encoder 特征的独立头） | 35.321507 | 61.415887 | 34.298934 | 6.873398 | 0.692782 |
| Swin-L-R E8 FULL | 45.317264 | 69.478042 | 46.041210 | 19.054865 | 7.679743 |
| Swin-L-R E11 FULL |  |  |  |  |  |

E6 五臂只是同一个 checkpoint 的冻结再导出（0 updates）而非五次训练；NATIVE 600/600 图逐行复现旧 NATIVE。FULL 在 BF16 分类/特征路径上，将外层残差和 reference 的 inverse sigmoid 以 FP32 组合（eps 1e-3），框保持 FP32 经过 sigmoid、几何解码和 Soft-NMS；E8/E11 均以相同 FULL 公式校验，H600 600 张、每图一次真 forward、无标签导出，stock Soft-NMS .80、行最多 300；不混用 NATIVE 与 FULL 的精度臂。E11 原始 FULL 候选库确已封存，另有下表四个成熟池评分，未见 E11 独立 E05 对应终态，故不拿成熟池分、E8 单模分或未执行的 scorer 代填。

### 2. 两个成熟池的同槽与追加

共同 REF：P13E2/P2E2 分别为 60.464079 / 60.376470；25 路，C3 保留且权重 4，总权重 P13/P2 = 42.5/38.5。现有成熟 LB **REF + E6 NATIVE×2 + B E10×2** 是本节当前对照，27 路、总权重 46.5/42.5；“×2”是**一个候选流的融合权重 2**，不是重复流、两模型或两次推理。新 L-R 候选入口与冻结旧池一致：源像素 xyxy 封存，检查类/分数与图尺寸，夹边后转换归一化坐标，confidence≥.001 与 NMS .70 作为融合入口；保留原 WBF/RealCredit／最终 Top100。该入口与单模 FULL 的 native Soft-NMS .80 是不同阶段。

| 已评分正式配方 | P13E2 | P2E2 | Δ vs 当前 LB（P13／P2，pp） |
|---|---:|---:|---:|
| E6 NATIVE 当前 L 槽，保留 B E10（27 路） | 60.523736 | 60.534129 | 0 / 0 |
| E6 FULL×2 替换 E6 NATIVE，保留 B E10（27 路） | 60.483949 | 60.547518 | −0.039787 / +0.013389 |
| E6 OFFSET×2 替换 E6 NATIVE，保留 B E10（27 路） | 60.525414 | 60.537248 | +0.001677 / +0.003119 |
| E6 ATSS×2 替换 E6 NATIVE，保留 B E10（27 路） | 60.578782 | 60.587893 | +0.055046 / +0.053764 |
| E6 ROI×2 替换 E6 NATIVE，保留 B E10（27 路） | 60.548363 | 60.519023 | +0.024626 / −0.015106 |
| E8 FULL×2 替换 E6 NATIVE，保留 B E10（27 路） | 60.563960 | 60.645944 | +0.040224 / +0.111815 |
| E11 FULL×2 替换 E6 NATIVE，保留 B E10（27 路） | 60.567239 | 60.629759 | +0.043503 / +0.095630 |
| 保留 E6 NATIVE／B E10，各×2；再追加 E11 FULL×2（28 路，总权重 48.5/44.5） | 60.608374 | 60.592104 | +0.084638 / +0.057974 |
| 保留 E6 NATIVE／B E10，再追加 E8 FULL×2（28 路） |  |  |  |
| 保留 E6 NATIVE／B E10，再额外追加 E6 NATIVE×2（28 路） |  |  |  |

E8 原 scorer 从 **25 路 REF + E8×2 + B E10×2** 合成，保 C3、不含 E6；其旧报告中 “vs B-only” 不等于 E8 又叠加到了当前 LB。E11 替换相对 E8 同槽 **+0.003279 / −0.016185 pp**；E11 自身追加相对自身替换 **+0.041135 / −0.037655 pp**。两池没有同一个明确领先配置。表中空白为未找到同口径正式结果，不是零收益。

历史另有**无 B 的 REF** 两项，不能填进上表 28 路追加栏：
- REF + E6 NATIVE×2：26 路，总权重 44.5/40.5，保历史 C3，60.513362 / 60.505020，较该 REF +0.049283 / +0.128550 pp。
- E6 NATIVE 以权重 4 换掉 C3：25 路，总权重 42.5/38.5，60.487699 / 60.597945，较该 REF +0.023620 / +0.221475 pp。

### 3. 训练、推理、checkpoint 与量测口径

| 端点／实际阶段 | 步数／位置 | 实测秒数（不是同一种计时） | CUDA 显存实测 |
|---|---|---|---|
| E6 原训练（Train1400，冻结 Swin-L backbone，BF16 AMP，fused AdamW FP32 state，无 EMA） | 6 轮 / **4,200** optimizer updates；完成写入 `train/endpoint.ckpt` | trainer `elapsed_wall_s=11230.803044`；独立外层 train lease `elapsed_lock_s=11248.783062` | trainer `peak_reserved=7,881,097,216` B = 7.339844 GiB；`peak_allocated=7,502,145,024` B = 6.986917 GiB |
| E6 原 NATIVE 导出（BF16 AMP，600 图） | 0 新更新、同 E6 权重 | export `elapsed_wall_s=255.861026` | export `peak_reserved=2,791,309,312` B = 2.599609 GiB；allocated 未记录 |
| E6 五臂共享导出（同一次特征路径，600 图） | 0 新更新、同 E6 权重 | 五臂合计 `elapsed_s=364.077658`；这不是某一个 FULL 臂专属耗时 | `peak_reserved=3,154,116,608` B = 2.937500 GiB；`peak_allocated=2,127,680,512` B = 1.981557 GiB |
| L-R E8 续训（冻结 backbone、BF16 AMP，恢复 E7 optimizer/scheduler/sampler/RNG） | 实际从 **4,900→5,600**，+700；E8 终点游标 next_epoch=9 / next_microbatch=0 / pending_accumulation=0 | 原 GPU 终态 `child_elapsed_s.fit=1893.988721`；该次总 lease 2188.723762 s（含 verify 和 export） | E8 700 步逐步日志 `reserved` 为 `torch.cuda.max_memory_reserved()`，最大 **7,876,902,912** B = 7.335938 GiB |
| L-R E8 FULL 600 图导出／恢复 | 原导出先写全 bank 再在写封条时故障；后续只读恢复验证 GZIP/600 图/坐标类分数/CRC，没有再推理 | 原失败子阶段 `child_elapsed_s.e8_full=283.623127`，含收尾故障；后验验证 0.241324 s（不是推理） |  |
| L-R E8→E11 续训（同 5,600 clock，不重置） | +2,100；E9 6,300 / E10 7,000 / E11 **7,700**；E11 终点游标 next_epoch=12 / next_microbatch=0 / pending_accumulation=0 | `per_phase.elapsed` fit E9 1883.111228，E10 1878.930562，E11 1879.734196，总 fit **5641.775987**；总 GPU lease（含独立 readback/export）5952.771633 s | 三个 700 步进程各自的 `torch.cuda.max_memory_reserved()` 最大：E9 **7,860,125,696** B、E10 **7,960,788,992** B（全续训段峰值 7.414062 GiB）、E11 **7,904,165,888** B |
| L-R E11 FULL 导出（600 图，600 次实际 forward） | 0 新更新、同 E11 权重 | export seal `wall_s=271.621173`；外层 export 子阶段 `elapsed=278.660156`，区别是初始化/退出等，不是两个导出 |  |

E8/E11 单模导出显存未见保存的 CUDA 峰值；GPU 终态里的 `device_after.used_mib=12` 是释放后采样，`resources.memory_peak` 是 cgroup 主存，均不能代填。E8/E11 的训练显存是步骤日志记录的 PyTorch reserved peak，非驱动瞬时占用。E8 初始真实训练 parent 是 E7 的 4,900 步恢复件（`runs/research/astra-codino-l-e24-continue-20261218a-order-r1/epoch-10/recovery-rolling/update-000000004900.ckpt`，SHA `ca266bd8e2ecabac1f527ab7ab0263ac40c1f0b4429a7cf480aed3a49fd99590`）。E6 NATIVE/FULL 是 4,200 步端点的不同读出，不是 E8 这一子阶段直接恢复的 checkpoint，也不表示 FULL 又训练了一次。

### 4. 可追溯证据（项目根相对路径）

- E6 原训练 `runs/research/astra-codino-swinl-train1400-20261218a/train/train-result.json` SHA `7b28720ac00189eaf7fafec05654a4eac647044d946266bac94cf595dca285f4`；同目录 `endpoint.ckpt` SHA `6df1872d992d8e647f1d124ba408d2cdd7c09d65110f301afbbc673c39364482`。原 `export/export-result.json` SHA `97d8eae4386fbe2104b67b002805f931b4a0e05a84da8da4d3acf57558b27e88`；GPU 阶段外层计时 `gpu-complete.json` SHA `502921523f46c944eac2ee697da2d3e854ab17d8924fc5cb6a5160239bc1d6d5`。
- E6 五臂 `runs/research/astra-swinl-e6-h600-precision-20261219a-r1/`：`export-seal.json` SHA `ca50baa60a9a62d32c1389c9dbb0538d595cf46ae9002d1ace0e114a0ac4079a`；`score-result.json` SHA `fe764b5b276d7586efa0cd101545171596628f0ec7a5f4f22559fb261e7c27ef`；`native-native.json` SHA `3709a352922e0b8f79a442d0d652ffeda3769b0167f47b605f6c61959eec10c0`；`native-full.json` SHA `89748de647ab3efa41828c1818ecb86c0275b02403ce76f5b38b68c930fa2257`；该目录 `source/PROTOCOL.md` 与 `source/score.py` 说明冻结序列和同槽规则。
- E6 的原 L/LB 对照 `runs/research/astra-codetr-l6-b10-append-dual-20261218a/complete.json` SHA `ca2b9b4eaea77d653b91bde1a5738db7fd3e581ce027b601e1856cf8387cfa93`；历史 C3 对照 `runs/research/astra-codino-l-e6-mature-20261218a/complete.json` SHA `5825d925a8096441e122523aed76a748515b860cc2430f991a8e04679423ce4e`。
- E8 训练包 `runs/research/astra-swinl-lr-e7-e8-20261219a-aux-deadline-r1/`：`gpu-terminal.json` SHA `da3d37aa1bf59370de247f92d4327ea16043910075919a726a20c77c78a42686`（保留原工程停止状态）；`epoch-readback.json` SHA `2ab0984ae98938df11292b51759520d6d9c24dd4014d2fa5abfd14388c46c8da`；`fit/rolling/update-000000005600.ckpt` SHA `7ba6e1b395198f7f1c7d4d5b6ac3420c58072148a49d8f81fdaf02b853ccbdc5`；`fit/progress.jsonl` SHA `a78f19297ff6526c3070b5c0c71ec05e379bd11d323bac6397f47d4c43940ac9`。
- E8 原导出已完整写出的 bank `e8_full/full.jsonl.gz` SHA `5fb67d529471625ff5a121fda8b23944794e58c2520f189590d68abc15bd778b`；后验收据 `runs/research/astra-swinl-lr-e8-without-seal-recovery-20261219a/recovery.json` SHA `8188d9a620d44d75fd19fa2c004053efa0104a3a554b26aa460919b0d653fe1a`，明确不是原生封条；正式单模与成熟双池 `runs/research/astra-swinl-lr-e8-recovered-formal-cpu-20261219a/parallel-45ee9b32/score-result.json` SHA `c5150bb5b0ad4b6b325e4f30a89b0c2f4642d1d20ed35399a80c8c568cb023ba`，相同目录上一级 `score_recovered_e8.py` 证明 REF+E8+B，而非保留 E6 并追加。
- E11 训练包 `runs/research/astra-swinl-lr-e8-e11-20261219a/`：`gpu-terminal.json` SHA `d588f9e4a4722558c1f541597862561154148c89415cc5a743085867649bcdd6`；`e11/epoch-readback.json` SHA `0d1ab472214ce18c02f30ab1d4f4cf4c8e0f28c3385dbea45161ca718d745060`；`e11/fit/rolling/update-000000007700.ckpt` SHA `1a268e5e414c188344a2611a4932105d2855a7dfdac40c76688b3eace8b7a974`。E9/E10/E11 的 `fit/progress.jsonl` SHA 分别 `f95eac3be986e38e7ceda5cc86461b79c24c511773b6e3d80806f104b5ac2468`、`7d526bcd7ff8e9c1462cbadc64d0e21f9de5fcc9bd8fd8f0b98609e065f4918f`、`055300bb4b953ec72ec0902ea06f0b8c2217f66b08e21566d87947edfdd5991d`。
- E11 导出 `runs/research/astra-swinl-lr-e8-e11-20261219a/e11/e11_full/export-seal.json` SHA `87233f016a9270188bdfb200f8f1c97e54667474d711316f9f206cba440b5423`，600 图 bank SHA `1ddd385e283193f2018d76073395d4062e0eb50c2b8f3e2b87dacd369aeee55a`；E11 正式同槽／追加 `runs/research/astra-detector-replay-l-e11-20261220a/complete.json` SHA `cfdcc3169a5795fbe0dd085513c1a2cf953a8fec99a87488ec4c462e633a38a8`、`label-free-seal.json` SHA `09caa645ba48c53aa32fa8859ef1d5e456ef6d7becfa6820e9e4298a31607e32`。

## Swin-B E10 / E20 与 B-RoI E2：正式封存证据

H600 600 图、4,028 GT、12 类，均为正式 E05。单模各自 native Top100，双池为成熟融合 S0（pre-SAM、无 HS），不是榜分。双池顺序 P13 / P2，增量单位 pp。原版 B E10 与冻结 Q32 为同 E10 权重的不同候选口径，不共用分数或对照。

| 单模 | mAP50–95 | AP50 | AP75 | AP90 | AP95 |
|---|---:|---:|---:|---:|---:|
| 原版 Swin-B E10 | 47.8671% | 74.8826% | 48.6994% | 19.7639% | 7.2464% |
| 原版 Swin-B E20 | 48.6877% | 76.5033% | 49.2030% | 19.5974% | 8.2913% |
| B-RoI 冻结 Q32 原生对照 | 48.7443% | 74.2567% | 51.0392% | 20.2612% | 7.7537% |
| B-RoI E2 R_RPN | 47.8959% | 76.1983% | 50.3362% | 13.7983% | 3.5626% |
| B-RoI E2 R_Mix | 45.9492% | 72.1596% | 48.7878% | 13.0915% | 3.7999% |
| B-RoI E2 U_Mix | 47.5774% | 75.2640% | 50.0917% | 14.0392% | 3.6411% |

E20 比 E10 单模 +0.8206 pp，AP50 / 75 / 90 / 95 为 +1.6208 / +0.5036 / −0.1666 / +1.0450 pp。Q32 历史 Top100 按原图序复核 mAP 和全部十档 IoU。R_RPN 为 R 头＋RPN；R_Mix 是同一个 R 头换 RPN/Q32/ATSS 组合候选；U_Mix 是独立 U 头和相同组合候选。R_RPN 的 AP50 比 Q32 高 1.9416 pp，AP90 / 95 低 6.4629 / 4.1911 pp。

| 双池 S0 | P13 mAP | P2 mAP | 对应增量（P13 / P2） |
|---|---:|---:|---|
| 成熟 REF，保留 C3 | 60.4641% | 60.3765% | 对照 |
| REF＋原版 B E10×2 | 60.4484% | 60.4480% | 较 REF −0.0157 / +0.0716 |
| REF＋原版 B E20×2 | 60.4241% | 60.3917% | 较 REF −0.0400 / +0.0152；同槽较 E10 −0.0243 / −0.0564 |
| REF＋L E6×2 | 60.5134% | 60.5050% | 原版 B 加路对照 |
| REF＋L E6×2＋原版 B E10×2 | 60.5237% | 60.5341% | 较 REF＋L +0.0104 / +0.0291；较 REF +0.0597 / +0.1577 |
| REF＋L E6×2＋冻结 Q32×2 | 60.5483% | 60.5319% | RoI 正确的同槽对照，不是原版 E10 |
| REF＋L E6×2＋E2 R_RPN×2 | 60.4614% | 60.4962% | 较 Q32 −0.0870 / −0.0356 |
| REF＋L E6×2＋E2 R_Mix×2 | 60.5139% | 60.4833% | 较 Q32 −0.0344 / −0.0486 |
| REF＋L E6×2＋E2 U_Mix×2 | 60.5271% | 60.4294% | 较 Q32 −0.0212 / −0.1024 |

- E10/E20 追加 B×2 均保留 C3，REF 25 路总权重 42.5 / 38.5，B×2 后 26 路 44.5 / 40.5。用同一次前向的 Raw300，不用单模 Top100；类内 NMS .70，冻结 WBF/RealCredit。E20 已有真正 E20 双池 B×2 终态，但没有“REF＋L 中替换 B”或“E20 替换 C3×4”的正式结果。
- RoI 保留 C3 和 L E6×2，只换 B×2，27 路总权重 46.5 / 42.5。Q32 Raw300 逐图和历史等同；E2 三臂用各自 pool 视图（最多 300）经类内 NMS .70。R_Mix−R_RPN +0.0526 / −0.0130、U_Mix−R_Mix +0.0132 / −0.0539，是已有三臂的配对差，不是新实验。
- 另有较旧的 B E10 **替换 C3×4**，不可与追加表混用：P13 V38-dual44-control-ECDet2 / P2 V38-dual22-control-ECDet2，原对照 60.3602 / 60.3621%，替换 60.3728 / 60.4446%，+0.0126 / +0.0826 pp；只替换 C3 同权 ×4，类内 NMS .70、WBF .75/.001、冻结 RealCredit。原评分停过，exact dual recovery 已正式完成。

### 训练、推理、显存与断点

| 资产 | 实际步数 | 训练耗时 | H600 原生前向/导出 | 峰值显存 |
|---|---|---|---|---|
| Swin-B E10 | E10／7,000 步 | systemd 训练服务墙钟 5,996.533 s，含加载/收尾；纯循环未单列；GPU lease 6,005.718 s | 导出服务墙钟 118.230 s（含初始化/导出、原生 Top100 和 Raw300 两个输出口径共用一次前向）；纯前向无独立值；GPU lease 127.614 s | 训练 max_memory_reserved 4,263,510,016 B（3.97 GiB）；导出峰值未单列 |
| Swin-B E20 | E20／14,000 步，从 E10 加 7,000 | E11–E20 训练进程 monitor 6,084.424 s；最后进度墙钟 6,073.904 s 是另一时间点 | forward.runtime_s 122.251 s（600 图同一次）；导出服务 123.315 s、GPU lease 132.481 s | 训练 reserved 4,582,277,120 B（4.27 GiB），前向 reserved 1,444,937,728 B（1.35 GiB） |
| B-RoI E2 | E1 700 步严格续跑，R/U 每臂 1,400 累计、追加 700；冻结 Q32 未训练 | 训练总墙钟未单列；成功 GPU lease 487.907 s 混合复核/训练/前向/收尾，不当训练时长；前 16 更新 8.428 s（局部） | 600 图共享 backbone 一遍；完整前向秒数未单列，前 32 图 7.317 s 是局部 | 未留实测峰值，6.8 GiB 是上限，不是用量；释放后 12 MiB 不是峰值 |

B-RoI CPU 正式补评 492.191 核秒 / 492.501 秒活动墙钟，不是训练或推理时间。E20 原生 CPU 评分 0.516 秒也不是前向。

**断点（仓库相对路径）**
- E10 根路径 runs/research/astra-codetr-swinb-last-stage-10e-dual-20261218a：fit/final-resume.pth E10/7000 SHA e9d4e5d0e67c7fa5710a42e438696abe5dbf9229d83270cfc5f4c6ddeafb89d5；fit/final-native.pth 推理 SHA 8d6cbb8eecae731b3bd973aaf48d8919d8bc5a0ecdfb3900bc982f9bbc251ebc。
- E20 根路径 runs/research/astra-codetr-b50-e20-hold-day-20261219a-r2/block-20：fit/epoch-20/resume-full.ckpt E20/14000 SHA ed8f6270fb693f27b10d0e0499c89d4dc7243afd14a67c354baa3a2f69ac785d；fit/epoch-20/native.pth 推理 SHA 4fac3300757e68206297cb1345c1ba80b16f3df1a61f4dccefb5995e54f1999b。
- RoI 根路径 runs/research/swinb-e10-roi-two-arm-night-20261219a-e1-cont-r3-20261220a：gpu/checkpoints/epoch-02-e3eba44752874573ab7aabae5d1c88ae.pth 成对 R/U E2/1400、微批偏移 0，SHA cb37263ace1bbde268edc581bf6826cd0ad68c41b2775b3a5cad1814e90fe574；gpu/U-final-raw.pth 是独立 U 权重，SHA 967e23d74d1b51b64e9e0b1a90d85435c3d10398ddd07ce4f1023f260c58362f。两个 R 评估分支共享成对态中的 R 头，不借用 U 路径。冻结 Q32 没有新权重。

**权威回执（以下路径均在 runs/research/ 下）**

| 内容 | 相对路径 | SHA256 |
|---|---|---|
| E10 原生正式评分 | astra-codetr-swinb-last-stage-10e-dual-20261218a/score.json | 2f9b56a36828ab0ea0985d27afb55057ca6e94f72f86754f2dfcb7c6c9562959 |
| E10 训练服务 | astra-codetr-swinb-last-stage-10e-dual-20261218a/fit-release.json | c3aecdfa3622784bf5bd24a847d85c8f2c019ba77d8748e9100877288439e5a3 |
| E10 训练 reserved | astra-codetr-swinb-last-stage-10e-dual-20261218a/fit/finished.json | 32355fac3625aba357dce24b2ebc80667ef663c0235c575f029f29ed1eb30576 |
| E10 原生导出 | astra-codetr-swinb-last-stage-10e-dual-20261218a/export-release.json | 480b0f852d8f9eb35ac55bb6a4e27bfbf2db28f95d952bc518621a28fc498301 |
| E10 C3×4 同槽 | astra-codetr-swinb-b10-dual-recovery-20261218a/dual-pool-score.json | 2df78b500b49fb945f913ebfc4042a9380b993c922e96fc2a8b91c7905a5c9c5 |
| E10 成熟 REF/L/B/LB | astra-codetr-l6-b10-append-dual-20261218a/complete.json | ca2b9b4eaea77d653b91bde1a5738db7fd3e581ce027b601e1856cf8387cfa93 |
| E20 训练与续训态 | astra-codetr-b50-e20-hold-day-20261219a-r2/block-20/fit/complete.json | 0a0633b29f5a460163f2a5be29708a357ce78ecd327a62df63d0e4aba8097256 |
| E20 前向和显存 | astra-codetr-b50-e20-hold-day-20261219a-r2/block-20/eval/forward.json | 752651fcb1fddf52ddfacd31ff3e43476af8db5018af69d4aca10f1fe021df4a |
| E20 原生正式评分 | astra-codetr-b50-e20-hold-day-20261219a-r2/block-20/eval/score.json | 43551d541f926eacd020297eda1e44ee7d6a7bdf2381551a2f4428230f55e44f |
| E20 +2 双池同槽 | astra-codetr-b50-e20-hold-day-20261219a-r2/block-20/mature-cpu-r1/complete.json | a644dc60271426c8164e26034860e6b3a12fa9a8e722dda46372ea3cf64274d6 |
| B-RoI GPU 终态 | swinb-e10-roi-two-arm-night-20261219a-e1-cont-r3-20261220a/gpu-terminal.json | b25d728be61cd32880909b28adf83b14e2cf0268a20b008e3ec5361d43744a40 |
| B-RoI 四原生视图与双池正式评分 | astra-b-roi-e2-s0-dual-20261220a/result/complete.json | 24a681e1dddf3bc881c02696933adfbcde98cbb0c656abb6e6d5c43a17a31ef6 |
| B-RoI CPU 终态 | astra-b-roi-e2-s0-dual-20261220a/terminal.json | 3f6135c6b5065f0007cf196b04ffe1b1bb1c4868494c5ab02008b6726a257570 |

所有值来自既有封存，没有补跑训练、评估、GPU、Test1000 或提交。
