# MMD R4-B P0 实施与执行手册

2026-11-24 JST · RTX 5050 Laptop 8 GB · 比赛截止 2026-12-27

## 1. 原始证据与冻结基线

历史正式最佳在旧 600 张上为 **48.5842% mAP50–95**、**53.1004% AP75**、**16.8719% AP90**。历史最佳单路 R1@1280 为 **45.2651%**。R4-A 的折外弱代理分数另计。其 E 上 B 增益 +0.0764 pp，C 为 −0.0901 pp，两者均未过晋级线。此前 Codex 审查停在十档 AP 表，已用现存原件补齐排序、几何、区间、Oracle 与最终判断。R4-A 未发生重新拟合或重新运行。未查到单独的 Claude R4-A 审查，Claude R4 全局报告含基于原件的 R4-A 解读。[R3 正式评分](../runs/val/mmd-r3-r0r1-b2long-150ep-score/comparison.json) · [R4-A 原计划](MMD_R4A_quality_geometry_plan.md) · [补齐的审查](MMD_R4A_result_review_codex.md) · [R4-A 正式评分](../runs/val/mmd-r4a-fold0-screen/comparison.json) · [拟合参数](../runs/val/mmd-r4a-fold0-screen/fit_parameters.json) · [诊断](../runs/val/mmd-r4a-fold0-screen/diagnostics.json) · [Codex R4](MMD_R4_independent_research_codex.md) · [Claude R4](MMD_R4_independent_research_claude.md)

| WBF 顺序 | 冻结成员 | 实际检测器 |
|---:|---|---|
| 1 | `a1024` | BT1-A，RGBDT 三模态 |
| 2 | `b2long_1024` | B2Long，RGB，1024 训练，种子 1 |
| 3 | `a1152` | BT1-A，RGBDT 三模态 |
| 4 | `b1152` | BT1-B，RGB |
| 5 | `b1024_flip` | BT1-B，RGB，水平翻转 |
| 6 | `a1024_flip` | BT1-A，RGBDT 三模态，水平翻转 |
| 7 | `r0_1024` | R0，RGB，1024 训练，种子 0 |
| 8 | `r1_1280` | R1，RGB，1280 训练，种子 0 |

保持逐图 batch 1、矩形 letterbox、FP32、conf .001、类内 NMS .70、单标签、单前向 max_det 1000、禁用内置增广。冻结方案用等权 WBF IoU .75，默认 `avg`、`allows_overflow=False`。合法框、严格高于 float32 .001、按置信度全图 Top 100、无类别配额。官方 12 类、原图归一化中心宽高、八位小数、平铺 ZIP 与回读评分保持相同。R4-A 历史回放和本轮权重复核均与 R3 正式分数一致。R4-B 及 Test1000 路径独立，历史产物保持原样。[R4-A 历史八路回放](../runs/val/mmd-r4a-replay-final/comparison.json) · [评分器](../e05_competition_eval.py) · [WBF 实现](../postproc_eval.py) · [ZIP 写入和回读](../make_results_zip.py)

R0 / R1 / B2Long 的正式训练均为 150 轮。原生峰值依次在第 150 / 130 / 142 轮，为 46.187% / 46.458% / 46.415%。本机有 R0/R1 的逐轮记录和训练 provenance，B2Long 用正式运行保存的训练与权重审查。R3 登记的最佳权重 SHA-256 前缀为 `3200a1eb127f` / `b10daf8eac0c` / `5145b081a3f3`。本机未存这三份权重实物，天选预检将核对完整哈希。BT1-A/B 本机权重与此前记录的哈希一致，两份摘要来自后续本机归档，历史候选采集未记录当时权重内容哈希。提交入口严格检查五份权重。[R3 训练审查](../runs/val/mmd-r3-r0r1-b2long-150ep-score/training_audit.json) · [BT1 权重来源](MMD_best_holdout.md) · [计划与早期历史](MMD_R3_experiment_ledger.md)

## 2. WBF 权重复核

CPU 复用原八路候选与旧 600 标签。Claude 诊断的已登记配置按相同成员顺序重放，正式实现执行 TXT/ZIP 回读和比赛评分；无新增权重网格。分数单位为百分比，差值为 pp。

| 配置 | 复核 mAP50–95 | 相对八路 | AP75 | AP90 |
|---|---:|---:|---:|---:|
| 原八路等权 | 48.5842 | 0 | 53.1004 | 16.8719 |
| RGB5 等权 | 48.9466 | +0.3624 | 53.3101 | 17.0525 |
| R1 ×2 | 49.1046 | +0.5204 | 53.9293 | 17.0193 |
| R1 ×3 | 49.2733 | +0.6891 | 54.4196 | 16.3306 |
| A ×0.5、R1 ×2 | **49.3281** | **+0.7439** | 53.9221 | 17.2077 |
| Claude 原实现，三路 A 权重为零、R1 ×2 | 48.8392 | +0.2550 | 52.5616 | 16.1906 |
| 真正移除三路 A、R1 ×2 | 48.8854 | +0.3012 | 52.6809 | 16.3796 |

原脚本权重按八路列表传入 WBF，库按加权置信和簇成员聚合。保留零权重成员会影响聚合中参与成员数与簇大小的关系，零权簇还可产生除零警告，复核按正式过滤去除非法框。仅为核实原报告运行该行。真正移除的行在调用 WBF 前移除三个成员。A 降权只针对现有模型和成员，A/B 的轮数、RGBDT 表示、种子、尺度和集成构成共同影响结果。同族不同强度成员改善也能解释收益，当前比较无法单独识别模态因果贡献。原八路含三路三模态模型，对规则的解释仍需见第 7 节。[Claude 原脚本](../runs/val/mmd-r4-claude-diagnostics/r4_diag12.py) · [Claude 原结果](../runs/val/mmd-r4-claude-diagnostics/diag12.result.json) · [正式 CPU 复核](../runs/val/mmd-r4b-p0/weight-review/comparison.json)

重新复现、同一 600 张重新分折、以及场景 Bootstrap 都是同样本的探索性证据，49.3281% 登记为探索性最佳，正式最佳继续为 48.5842%。364 个复核代理场景配对 Bootstrap 300 次，mAP 差值的 95% 区间依次为 RGB5 [−0.2416,+0.8030]、R1×2 [+0.0982,+0.8617]、R1×3 [−0.0318,+1.0424]、A×0.5/R1×2 [+0.1956,+1.1112]、零权重 A [−0.5938,+0.7946]、真正移除 A [−0.5951,+0.8177] pp。R1×3 的 AP90 下降 0.5413 pp。探索最佳的三轮车只有 10 个 GT，类 AP +5.4084 pp，贡献 +0.4507 pp 的 12 类宏增量，剔除该类后其余 11 类 +0.3198 pp。剔除 ball、tricycle、boat、uav 后的其余八类仍 +0.4295 pp。145 张新场景代理切片的已出现类别 mAP 为 35.2843%→36.0263%，455 张共享代理切片为 52.7115%→53.3343%。RGB5 整体 +0.3624 pp，去四个稀有类的八类均值 −0.0693 pp。历史同配方 A1024/B1024 分别约 42.3655%/42.3925%，配对区间跨零，暗场切片 A 高 2.23 pp。逐类及十档 AP、场景支持数、尺寸和覆盖原件保存在本轮 JSON。[权重复核原件](../runs/val/mmd-r4b-p0/weight-review/comparison.json) · [同配方模态比较](../runs/val/mmd-r4-claude-diagnostics/diag5.result.json)

## 3. GPU 候选矩阵、裁片和预算

| 顺序 | 独立候选 | 冻结权重 | 图像输入 | 验证变量 | 单路时间估算 |
|---:|---|---|---|---|---:|
| 1 | `r0_1280` | R0 best.pt | 全图 1280 | 对历史 R0@1024 / R1@1280，分开训练尺度和推理尺度 | 25–55 s |
| 2 | `r1_1024` | R1 best.pt | 全图 1024 | 对历史 R1@1280 / R0@1024，完成交叉对照 | 20–45 s |
| 3 | `r1_1280_flip` | R1 best.pt | 全图 1280，HFlip | 对历史未翻转 R1，评估互补 | 25–60 s |
| 4 | `r1_1408` | R1 best.pt | 全图 1408 | 高分辨率及第一组裁片预算对照 | 30–65 s |
| 5 | `r1_1536` | R1 best.pt | 全图 1536 | 固定权重高分辨率探针及第二组裁片预算对照 | 35–85 s |
| 6 | `r1_tiles_2x2` | R1 best.pt | 4 个 704 重叠裁片 | 约 20% 重叠，较大视野、较少接缝 | 70–160 s |
| 7 | `r1_tiles_3x3` | R1 best.pt | 9 个 512 重叠裁片 | 约 20% 重叠，更小视野、较多接缝 | 120–270 s |
| 8–9 | `soup_r0_r1_1024`、`soup_r0_r1_1280` | R0/R1 等权平均 | 全图 1024、1280 | 同初始化同种子，检验不同训练尺度的模型能否平均 | 45–105 s |
| 10 | `b2long_1280` | B2Long best.pt | 全图 1280 | R0/B2Long Soup 的 1280 同尺度亲本对照 | 25–60 s |
| 11–12 | `soup_r0_b2long_1024`、`soup_r0_b2long_1280` | R0/B2Long 等权平均 | 全图 1024、1280 | 同初始化同训练尺寸，检验不同种子的参数平均 | 45–105 s |

估算基于 R3 在同一 GPU 上的 600 图 R0@1024 **23.47 s**、R1@1280 **23.71 s**、B2Long@1024 **21.76 s**。五个原全图通道约 **2–5 分钟**，两路裁片约 **3–7 分钟**，Soup 四路与亲本增补约 **2–5 分钟**。含两次 CPU 权重构造、进程启动、显存和磁盘余量，留出集计划任务预留 **10–22 分钟**。Test1000 八路历史同协议总计约 335 s/600 图，外推约 9.3 分钟，本轮预留 **10–16 分钟**。两任务都手动运行时预留 **20–38 分钟**，另计天选 CPU 正式评分。新通道的实测按 JSON sidecar 报告。[R3 实测 `inference`](../runs/val/mmd-r3-r0r1-b2long-150ep-score/comparison.json) · [BT1 实测](../runs/val/bt1ab-candidate-eval/comparison.json) · [BT1 flip 实测](../runs/val/bt1-followups/tta/comparison.json)

- **原图与目标尺寸。** 600 张可见光为 551 张 1920×1080 PNG 和 49 张 640×360 JPG。GT 框在原图上的面积平方根按 <32、[32,96)、≥96 px 分档，分别是 459 / 1850 / 1719 个。历史八路原候选在 IoU .90 仅覆盖 43/459 个小目标，融合后 Top100 为 15/459。1080p 有更多原生细节可用，360p 另做切片报告。
- **裁片与全图对照。** 固定均匀网格，以原图两轴尺寸计算并对齐外边界。1920×1080 的首片大小约 1067×600 / 738×415；640×360 为 356×200 / 246×138。2×2@704 对全图@1408，3×3@512 对全图@1536，名义平方尺寸预算各自相等。实际矩形 padding、逐片启动、NMS 和数据开销有差异。比较实测输入像素、同步前向耗时和逐次推理墙钟，对照 R1@1280 全图，也评估 R1@1280 加裁片和预算对应全图加裁片。
- **坐标与边缘。** 裁片推理在原图上截 RGB，使用同一固定 R1，不读取 GT；逆 letterbox 后加裁片原点回原图并归一化。内部接缝 1 px 内、中心落在该片归属区外的贴边框丢弃。真正外边界保留，其他接缝候选按类别用固定 .70 NMS 去重复，不拼接两个部分框。记录裁片范围、归属区、保留框来源和距四边的像素、接缝/NMS 丢弃数。R1 全图与切片分开保存，用全图补全局上下文及跨裁片目标。Flip 复用原实现，在原图尺度将 `[x1,x2]` 映成 `[W-x2,W-x1]`。
- **实测与恢复。** 1408 / 1536 逐图、FP32、stride 整除，记录每次模型输入 H×W、像素数、GPU 前向同步时间、predict 墙钟和 allocator 峰值 allocated/reserved。GPU 峰值来自 PyTorch 分配器。启动和 warmup 计入墙钟，前向计时单列。OOM 等单路失败记录运行日志和退出码，后续通道仍可执行。完整的通道提交由 sidecar 最后发布，重启时验证哈希并跳过。未完整的通道从首图重采，先前成功通道无需重跑。重启复用同名结果目录，提交完成的缓存哈希异常时直接失败以保留证据。
- **历史 ROI。** RGB/RGB+IR 的 64 px ROI 回归为 46.7587%/46.8000%，低于 46.8626% 六路基线。ROI 用 B 的 proposal 训练、给六路评分框精修，有提议分布偏差、局部像素受限、缺真正折外，且不会生成未被原提议覆盖的对象。此轮切片直接检测原图网格，有机会新增目标；两者分别记录。[历史 ROI](../runs/val/bt1-roi-refine-retry1/comparison.json) · [R4 Codex 目标尺寸和覆盖](MMD_R4_independent_research_codex.md) · [预注册通道](../r4b_collect_candidates.py)

### Model Soup

R0/R1 的训练 provenance 已确认来源为同一 YOLO11s 初始化，种子均为 0。B2Long 的准备记录为相同初始化、种子 1 的冷启动，实际 provenance 和三个 `best.pt` 实物在天选核对。两个配方各自检查父权重 SHA-256、RGB/初始权重来源、模型模块结构、类别、stride 和参数形状；只在 CPU 上生成 50/50 权重及可核验来源清单。生成路径为 `runs/val/mmd-r4b-p0/soups/<recipe>.pt` 和同名 JSON。浮点状态在 FP32 平均，保留 R0 的整数 BN 计数；不做 BN 适应。每组固定配方仅合成一次，各推理尺寸复用该权重。若兼容性失败，记入该组准备日志并跳过本组前向，其余通道继续。[B2Long 启动证据](MMD_R3_B2Long_preparation.md) · [CPU 构造入口](../r4b_soup.py)

每个分辨率对比 Soup 单模型、同分辨率两个亲本、亲本两路等权 WBF，并记录 Soup 单路加入历史八路的结果。旧 R0@1024/R1@1280/B2Long@1024 直接复用，R0@1280、R1@1024 与原七路实验共享。单路若在一个尺度比两个亲本都低至少 0.5 pp，则该尺度止损；如两个尺度都触发，则停止扩展该配方。单模型接近较强亲本时，另看能否以一次前向替换两路 WBF，AP75/AP90 仍应守住。旧 600 的起步信号需按第 4 节独立确认。

## 4. CPU 评分与决策

天选评分入口从已解包的官方 Train2000 读取标签和尺寸，从冻结旧缓存与本轮缓存读取候选。每路单独评分并单独加入八路，固定额外组合为 R0、R1 各自两尺度融合、交叉四路、R1 三尺度加 flip、全图 R1@1280 分别加两种裁片、对应预算全图加各自裁片、八路加 flip 和 2×2，以及 Soup 所需的同尺度亲本 WBF。再纳入八路等权、预登记权重、RGB5 与 RGBDT3 消融以及同尺度历史单路对照。全矩阵 50 组，直接按配置运行，不扫描融合阈值。分数按比赛 TXT/ZIP 精度回读，报告 mAP50–95、mAP50、AP75/AP90/AP95、十档和 12 类。覆盖诊断采用同类一对一匹配，另计超过全图和冻结八路的独有匹配，并报告原图尺度和三种目标尺寸。场景重采样按复核联组配对，按旧组表给共享与新场景切片。按个别和合计稀有类的敏感性检视宏 AP。各配置记录通道数与新增时间，单位 GPU 时间收益按同样本的实测秒数与 AP 差计算。[固定评分矩阵和指标](../r4b_evaluate.py) · [历史留出场景组](../runs/val/mmd-r4a-scene-reviewed.json) · [场景切片](../runs/val/mmd-r4-claude-diagnostics/scene_lists.json)

- 先审查融合 ≥+0.4 pp、AP75/AP90 稳健、收益跨多个场景和类别的配置，并要求高 IoU 独有覆盖可解释提分。收益 ≤+0.1 pp 且缺定位机制证据时停止扩大该通道预算。
- 结合小目标 .75 覆盖与大目标 AP 判断切片。若预算相近的整图收益更大、裁片只增 .50 候选或显著伤大目标与背景精度，停止追加切片预算。箱形变和边缘截断单独看。
- 1536 正式训练先等固定 1408/1536 结果及 8 GB 资源数据。只有新尺度高 IoU 与融合增益稳定时，才设计短的 batch/显存和等 GPU 小时训练对照。
- 有强信号时，先请求可用且获准的官方训练侧可靠场景分组。预先冻结少量配方和同一比较，在训练中彻底排除所选 200–350 张完整场景，并用剩余训练图重训所需的少量代表性模型。保存旧 600 仅作探索基准，独立组以支持数和置信区间呈现。若无法得到兼顾训练规模、稀有类与场景隔离的分组，继续按探索性结论管理。未排入 R4-A Fold1 或默认使用 334 图代理。[有限资源与独立验证设计](MMD_R4_independent_research_codex.md) · [全局台账](MMD_global_research_backlog.md)

## 5. 标注噪声人工复核

审核包共 **380 条**待人工判断。HTML 提供原图对应的可见光、红外、深度预览、GT 和按模型标色的预测框。JSON 保留官方 ZIP 成员路径、原图上的坐标、类别、置信度、来源及对应 IoU。每包的 `review.csv` 提供明确漏标、疑似漏标、GT 框定位异常、类别标注错误、模型真实误检、模型共同定位偏差和无法确定七类填写项。

| 审核包 | 数量和证据 | 打开 |
|---|---|---|
| 旧 600 诊断 | 282 条。精确复现 216 个高置信背景假阳性，light/car/sign/person 分别为 77/49/30/29。另有 45 个四模型共同残差、20 个稀有类实例和 1 处重复 GT。 | [旧留出集审核](../runs/val/mmd-r4b-label-audit/historical/index.html) |
| 跨划分相似图 | 官方原包确认 1 个 RGB 与 Depth 完全相同、IR 不同的图像对，同类最佳标注 IoU 为 .653–.928，八框中两个达到 .90。另有 87 对 Codex 近重复候选。 | [跨划分诊断](../runs/val/mmd-r4b-label-audit/cross_split_diagnostic/index.html) |
| 训练侧 | 10 条，来自与旧留出场景隔离的 539 张中的 11 张。9 个罕见类来自 81 张 Fold0 E，另有 1 对训练侧相似图；预测只来自折外 E。 | [训练侧审核](../runs/val/mmd-r4b-label-audit/training_side/index.html) |

Claude 原五模型残差汇总已保留。Mac 缺少 B2 60 轮候选，现用 R0、R1、B2Long 及 BT1-B 四份缓存优先抽 45 例。候选来自 2,605 个四模型均有符合条件预测的 GT，模型间中位 IoU ≥.80 且平均框与 GT IoU ≤.70，每类最多选五例。现有待审案例为四模型取样，不能用于推断标注错误率。没有人工审查结论。旧 600 与跨划分诊断仅供描述，禁止进入训练、调参和模型选择。训练侧修订另有其独立证据与人工流程，本轮标签保持原样。[审计汇总](../runs/val/mmd-r4b-label-audit/summary.json) · [Claude 五模型定位原件](../runs/val/mmd-r4-claude-diagnostics/diag3.result.json) · [Claude 背景分布原件](../runs/val/mmd-r4-claude-diagnostics/diag9.result.json) · [入口](../r4b_label_audit.py)

若要精确复核五模型逐例残差，使用天选的 B2 60 轮原候选和相同官方 Train2000 ZIP。另行增量推送审计工具及已保存的近重复链接数据，天选已由 R4-A 生成折外候选。以下路径假设官方原包在 `datasets/Train2000.zip`，如位置不同只更改该 ZIP 参数。Windows 复核写入全新目录。

```zsh
cd /Users/hualaiwu/Documents/mmd
python3 sync_windows.py push --file r4b_label_audit.py \
  --file runs/val/mmd-r4b-label-audit/cross_split_links.json
```

```powershell
Set-Location C:\Users\96451\projects\mmd
$audit = 'runs/val/mmd-r4b-label-audit-five-models-logs'
New-Item -ItemType Directory -Force $audit | Out-Null
& 'C:\anaconda3\Library\bin\conda.bat' run --no-capture-output -n fusion python -B -u r4b_label_audit.py `
  --train-zip datasets/Train2000.zip --codex-links runs/val/mmd-r4b-label-audit/cross_split_links.json `
  --output runs/val/mmd-r4b-label-audit-five-models 1> "$audit/stdout.log" 2> "$audit/stderr.log"
$LASTEXITCODE | Set-Content "$audit/exit_code.txt"
```

## 6. 同步、预检与执行

从日常能连接天选的 Mac 终端执行。第一条同步五份新执行文件，第二条补 Windows 评分需要的三份小型既有证据，已存在的文件保留。R3 与 R4-A 已使用的 `r3_long_eval.py`、`r3_evaluate.py`、`make_results_zip.py`、`bt1ab_candidate_eval.py`、`bt1ab_followup_eval.py`、`e05_competition_eval.py`、`e06_inference_eval.py`、`postproc_eval.py`、`r4a_quality_geometry.py`、`r4a_scene_split.py`、Ultralytics fork 及冻结 holdout 清单仍由天选现有工作区提供。第一次增量推送在当前代理环境的 SSH 建联阶段被拒绝。以下用日常终端同步和核验，耗时实验在天选执行。[增量同步器](../sync_windows.py)

```zsh
cd /Users/hualaiwu/Documents/mmd
python3 sync_windows.py push \
  --file r4b_collect_candidates.py --file r4b_soup.py --file r4b_evaluate.py \
  --file run_mmd_r4b_windows.ps1 --file run_mmd_test1000_windows.ps1
python3 sync_windows.py push --missing-only \
  --file runs/val/mmd-r4a-scene-reviewed.json \
  --file runs/val/mmd-r4-claude-diagnostics/scene_lists.json \
  --file runs/val/mmd-r4-claude-diagnostics/diag12.result.json
```

上传后可对第一条加 `--dry-run`，预期五个文件均为 unchanged。在 SSH 中可先执行 `pwsh -NoProfile`。天选预检检查环境、输入清单、GPU 和原七路的两个必需权重。Soup 的额外来源由各组 CPU 构造阶段独立核验。预检返回 0 后手动启动。

```powershell
Set-Location C:\Users\96451\projects\mmd
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_r4b_windows.ps1 -Mode Preflight
Get-Content runs/val/mmd-r4b-p0-logs/preflight/stdout.log
Get-Content runs/val/mmd-r4b-p0-logs/preflight/stderr.log
```

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_r4b_windows.ps1 -Mode Launch
```

调度以当前用户登录态运行，正常 SSH 断线后继续。阶段 stdout/stderr 直接保存。CPU 权重构造日志在 `prepare_soup_r0_r1`、`prepare_soup_r0_b2long`。查询实际退出码及日志如下。

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_r4b_windows.ps1 -Mode Status
$job = 'runs/val/mmd-r4b-p0-logs'
Get-Content "$job/job.log" -Tail 20
Get-Content "$job/r1_1536/stdout.log" -Tail 20
Get-Content "$job/r1_1536/stderr.log" -Tail 20
Get-Content "$job/prepare_soup_r0_b2long/stderr.log" -Tail 20
Get-Content "$job/exit_code.txt"
Get-ChildItem $job -Recurse -Filter exit_code.txt |
  Select-Object FullName, @{n='ExitCode';e={(Get-Content $_.FullName -Raw).Trim()}}
```

如需主动停止，执行 `New-Item "$job/stop.request" -ItemType File`，采集在当前图结束后退出 75。恢复前移除该文件，再执行 Launch。计划任务可以凭完整缓存跳过已完成通道。单组兼容性失败跳过本组，流水线继续其他组，整体保留非零退出码。

GPU 计划任务结束后，在天选手动启动独立 CPU 评分任务。入口用 `--available` 读取已完成候选及所有对应对照，缺失通道和失败日志位置会记录到报告。若后续补全了失败通道，改用新输出 `-ScoreId scored-retry1`。此方案的核验、权重构造、采集和完整正式评分都可在天选完成。

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_r4b_windows.ps1 -Mode Score
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_r4b_windows.ps1 -Mode ScoreStatus
$cpu = 'runs/val/mmd-r4b-p0-cpu-logs/scored'
Get-Content "$cpu/score/stdout.log" -Tail 20
Get-Content "$cpu/score/stderr.log" -Tail 20
Get-Content "$cpu/exit_code.txt"
```

全部通道完成后，从 Mac 拉回结果、日志、候选、裁片来源和 Soup 清单。模板中的 `scored` 应与实际 ScoreId 一致。完整 pull 要求路径存在。若某组兼容性失败或高分辨率失败，可删去对应缺失候选和未出现的阶段路径，仍能拉回 CPU 已评分的子集。只看结论时，可单独拉回 `runs/val/mmd-r4b-p0/scored/comparison.json`。

```zsh
cd /Users/hualaiwu/Documents/mmd
r4b_root=runs/val/mmd-r4b-p0
r4b_logs=runs/val/mmd-r4b-p0-logs
r4b_cpu=runs/val/mmd-r4b-p0-cpu-logs/scored
r4b_channels=(r0_1280 r1_1024 r1_1280_flip r1_1408 r1_1536 r1_tiles_2x2 r1_tiles_3x3
              soup_r0_r1_1024 soup_r0_r1_1280 b2long_1280 soup_r0_b2long_1024 soup_r0_b2long_1280)
r4b_pull=(--file "$r4b_logs/job.log" --file "$r4b_logs/exit_code.txt"
          --file "$r4b_root/scored/comparison.json"
          --file "$r4b_cpu/job.log" --file "$r4b_cpu/exit_code.txt"
          --file "$r4b_root/soups/soup_r0_r1.json" --file "$r4b_root/soups/soup_r0_b2long.json")
for r4b_stage in preflight prepare_soup_r0_r1 prepare_soup_r0_b2long "${r4b_channels[@]}"; do
  for r4b_log in stdout.log stderr.log exit_code.txt; do
    r4b_pull+=(--file "$r4b_logs/$r4b_stage/$r4b_log")
  done
done
for r4b_log in stdout.log stderr.log exit_code.txt; do
  r4b_pull+=(--file "$r4b_cpu/score/$r4b_log")
done
for r4b_channel in "${r4b_channels[@]}"; do
  r4b_pull+=(--file "$r4b_root/candidates/$r4b_channel.json.gz" --file "$r4b_root/candidates/$r4b_channel.json")
  if [[ "$r4b_channel" == r1_tiles_* ]]; then
    r4b_pull+=(--file "$r4b_root/candidates/$r4b_channel.tiles.json.gz")
  fi
done
python3 sync_windows.py pull "${r4b_pull[@]}"
```

## 7. Test1000 冻结基准与线上规则

| 条款 | 已核实依据与本地准备 |
|---|---|
| 文件名 | Notebook 提交提示为 `results.zip`，PDF 第 7 页印作 `resuls.zip`。本地生成 `results.zip`，上传前由队长核对当前平台提示。 |
| 结构 | PDF 要求每图一个同名 TXT、空图保留空文件。准备 ZIP 顶层平铺 1,000 个 TXT，提交前仍以队长 Notebook 当前说明核对目录结构。 |
| 类别、坐标、置信度 | ID 0–11 顺序见 PDF 第 3 页。每行六项，原图归一化的中心 x/y/宽/高加置信度，合法范围 [0,1]，每图最多 100。 |
| 三模态 | PDF 明确要求三模态读取与融合。冻结方案确实有 A 的三模态通道，同时有 RGB-only 成员。现有规则未说明混合集成是否要求每个成员读取三模态，需确认。 |
| 外部预训练 | PDF 禁止私自扩充外部数据，并未明示曾用于 BT1/R0/R1/B2Long 的外部预训练参数是否允许。需确认，禁止在不明时自行解释为许可。 |
| 全量 2000 训练 | PDF 明确 2,000 组均为官方训练数据，未说明是否要求保留本地验证划分或对最终全量训练另有限制，需确认。 |
| 提交次数 | PDF 与现有 Notebook 文字未写每日或总限额。公开检索未找到这项竞赛的可核实限制，队长账号须核对每日、总量、计数重置和重提规则。 |
| 测试用途 | 官方 Test1000 只用于冻结模型推理和打包，无标签驱动、无训练、伪标签、BN 适应、模型选择或参数调整。Mac 原始 ZIP 的文件目录核对为三模态各 1,000 个同名文件。 |

[原始比赛 PDF，第 1–7 页](跨校竞赛说明.pdf) · [项目保存的 Notebook 提交提示](COMPETITION_REQUIREMENTS.md)

天选应已有 `datasets/Test1000/{visible,infrared,depth}`。提前核对目录位置与必需权重。独立计划任务沿用冻结八路和串行推理，任务名 `MMD-Test1000-Baseline`，任何一路失败都不会打包。GPU 完成后用同一处理实现生成并回读本地 ZIP，独立保存 `submission_manifest.json`。需要首次线上基准时优先用该配置，前提是当前提交规则允许。平台提交由队长手动操作。

```powershell
Set-Location C:\Users\96451\projects\mmd
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_test1000_windows.ps1 -Mode Preflight
Get-Content runs/val/mmd-test1000-baseline-logs/preflight/stdout.log
Get-Content runs/val/mmd-test1000-baseline-logs/preflight/stderr.log
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_test1000_windows.ps1 -Mode Launch
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_test1000_windows.ps1 -Mode Status
Get-Content runs/val/mmd-test1000-baseline-logs/job.log -Tail 20
Get-Content runs/val/mmd-test1000-baseline-logs/package/stdout.log -Tail 20
Get-Content runs/val/mmd-test1000-baseline-logs/package/stderr.log -Tail 20
Get-Content runs/val/mmd-test1000-baseline-logs/exit_code.txt
```

```zsh
cd /Users/hualaiwu/Documents/mmd
python3 sync_windows.py pull \
  --file runs/val/mmd-test1000-baseline/results.zip \
  --file runs/val/mmd-test1000-baseline/submission_manifest.json \
  --file runs/val/mmd-test1000-baseline-logs/job.log \
  --file runs/val/mmd-test1000-baseline-logs/exit_code.txt
```

## 8. 工程核验与未执行项

- 短 CPU 测试覆盖裁片几何、类内 NMS、Flip 逆变换、缓存恢复和冻结八路打包。Soup 通过小型 CPU checkpoint 兼容性、平均、YOLO 回读和不兼容失败隔离测试。Windows 正式亲本实物和新候选等待实机运行。
- 未启动任何 GPU 任务，也未向平台提交。R4-B 实测性能、显存、评分和对 50% 的影响等待手动采集。天选环境需先完成增量同步和预检。Mac 无 PowerShell，本地未运行调度器。

## 9. P0 正式结果与后续融合消融

天选正式结果覆盖 12 个通道、50 组。以下均为同一旧 600 张留出集，增益以 48.5842% 等权八路为参照。[P0 正式结果](../runs/val/mmd-r4b-p0/scored/comparison.json)

| 方案 | mAP50–95 | AP75 | AP90 | mAP 增益配对区间（pp） |
|---|---:|---:|---:|---:|
| 等权八路 | 48.5842% | 53.1004% | 16.8719% | — |
| A×0.5、R1 原图×2 | 49.3281% | 53.9221% | 17.2077% | [+0.196, +1.111] |
| 等权八路加 R1@1280 Flip | 49.1522% | 53.7955% | 17.1680% | [+0.202, +0.817] |
| 等权八路加 R1@1536 | 49.0254% | 54.6255% | 16.8831% | [+0.075, +0.975] |
| 等权八路加 Flip 与 2×2 裁片 | 49.2039% | 54.3775% | 16.5442% | [+0.174, +0.996] |

Flip 与 1536 各使最终 IoU .90 一对一匹配由 945 增至 960，但各自独有匹配与收益无法直接相加。剔除三轮车后，1536 和 Flip 仍相对等权八路改善 +0.4794 和 +0.3368 pp。2×2 裁片在既有 Flip 组合上只增加 +0.0517 pp，AP90 下降 0.6238 pp，因此只保留为半权重补充。两组 Soup 均触发 STOP。B2Long@1280、R1@1024、1408、3×3 裁片留在 P0 原报告，本轮优先预算给 Flip 与 1536。

| 新组合 | 隔离变量 |
|---|---|
| `equal_flip_1536` | 等权八路同时加入两个整图视图 |
| `weighted_flip`、`weighted_1536` | 49.3281% 加权参照逐个增补 |
| `weighted_flip_1536` | 加权参照同时增补两个整图视图，主试验 |
| `weighted_flip_1536_r1_original_x1` | 同一成员下检验 R1 家族投票变强的影响 |
| `weighted_flip_tiles2` | 加权 Flip 后把 2×2 裁片控制为 0.5 权重 |
| `weighted_flip_1536_tiles2` | 主试验补入同样半权重裁片 |

天选只读三路新候选及八路历史候选，共执行七个新组合与两个复算参照。复用 WBF IoU .75、Top-100、正式 ZIP 回读、十档评分和相同 300 次场景抽样，报告相对等权八路与 49.3281% 加权参照的配对差值。正式 P0 候选的 SHA 和两个已记录参照用于核验。按 P0 正式评分的 CPU 用时估算约 1–2 分钟。突破 50% 仍属于旧留出集探索结果，主要看相对加权参照的配对区间、高 IoU 和剔除稀有类后的稳定性。

```zsh
cd /Users/hualaiwu/Documents/mmd
python3 sync_windows.py push --file r4b_evaluate.py --file run_mmd_r4b_windows.ps1
```

```powershell
Set-Location C:\Users\96451\projects\mmd
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_r4b_windows.ps1 -Mode Score -ScoreId scored-fusion-followup -FusionFollowup
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_r4b_windows.ps1 -Mode ScoreStatus -ScoreId scored-fusion-followup
$log = 'runs/val/mmd-r4b-p0-cpu-logs/scored-fusion-followup'
Get-Content "$log/score/stdout.log" -Tail 15
Get-Content "$log/exit_code.txt"
```

```zsh
python3 sync_windows.py pull --file runs/val/mmd-r4b-p0/scored-fusion-followup/comparison.json
```

## 10. 最后一批缓存融合与执行命令

P0 50 组及补充 9 组已完成。49.6819% 的 `weighted_flip_1536_tiles2` 是当前最高参照，49.6714% 的 `weighted_flip_tiles2` 是低成本参照。F1–F8 与已评分配置逐个核对成员顺序和权重，均为新配方。原 12 个候选采集任务无需重做，本批仅加载 R1 Flip、1536、2×2、1024 及 B2Long@1280 的既有候选，再加历史八路缓存。复用官方归档回读和原 300 次同种子场景抽样。对 48.5842%、49.3281%、49.6819%、49.6714% 四个原分数做校验性回放，目的是获得相同抽样下的配对差值。另计算 B2Long@1280 对当前四路 R1 原候选并集、1536 对其余三路 R1 原候选的同类一对一覆盖和独有匹配，不增加评分配置。

| 编号 | 参照 | 本次改动 | 视图数 |
|---|---|---|---:|
| F1 | 49.6819% | 加 B2Long@1280 ×1 | 12 |
| F2 | 49.6819% | 加 R1@1024 ×1 | 12 |
| F3 | 49.6819% | 两个视图均加入，各 ×1 | 13 |
| F4 | 49.6819% | R1@1280 原图由 ×2 减至 ×1 | 11 |
| F5 | 49.6714% | 加 B2Long@1280 ×1 | 11 |
| F6 | 49.6714% | R1@1280 原图由 ×2 减至 ×1 | 10 |
| F7 | F4 | 加 B2Long@1280 ×1 | 12 |
| F8 | F4 | 加 B2Long@1280、R1@1024，各 ×1 | 13 |

F4/F6 控制原图重复增权，F7/F8 检查在减权后加入更多模型视图的边际作用。保持其他全部参数，包括 A×0.5 和 2×2×0.5。按两轮实耗外推预留天选 CPU **2–3 分钟**。比较 mAP、AP75/AP90/AP95、配对区间、稀类敏感性及增量 GPU 成本。没有超过 49.6819% 时保留当前最高，极小收益且增加成本时保留低成本版本。完成本批即停止追加后处理搜索。 [完整审查](MMD_R4B_result_review_codex.md)

### 增量推送与手动执行

```zsh
cd /Users/hualaiwu/Documents/mmd
python3 sync_windows.py push --file r4b_evaluate.py --file run_mmd_r4b_windows.ps1
```

```powershell
Set-Location C:\Users\96451\projects\mmd
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_r4b_windows.ps1 -Mode Score -ScoreId scored-final-followup -FinalFollowup
pwsh -NoProfile -ExecutionPolicy Bypass -File .\run_mmd_r4b_windows.ps1 -Mode ScoreStatus -ScoreId scored-final-followup
$log = 'runs/val/mmd-r4b-p0-cpu-logs/scored-final-followup'
Get-Content "$log/score/stdout.log" -Tail 20 -Wait
```

完成后按 Ctrl+C 结束日志跟踪。检查退出码为 0 后再读 JSON 排名。stderr 先用 `Get-Content "$log/score/stderr.log" -Tail 30` 查看。

```powershell
Get-Content "$log/exit_code.txt"
$p = 'runs/val/mmd-r4b-p0/scored-final-followup/comparison.json'
$r = Get-Content $p -Raw | ConvertFrom-Json -AsHashtable
$r['cases'].GetEnumerator() |
  Sort-Object { [double]$_.Value['metrics']['mAP50-95'] } -Descending |
  ForEach-Object { '{0,-32} {1:F4}%' -f $_.Key, (100 * $_.Value['metrics']['mAP50-95']) }
```

```zsh
cd /Users/hualaiwu/Documents/mmd
python3 sync_windows.py pull --file runs/val/mmd-r4b-p0/scored-final-followup/comparison.json
```

### 旧两轮日志与独立清单的精确增量拉回

本机已有两份报告及报告内嵌 sidecar。下列路径仅补日志、12 份小 sidecar 和两份 Soup manifest。可以和 F 批评分分开执行。

```zsh
cd /Users/hualaiwu/Documents/mmd
r=runs/val/mmd-r4b-p0
g=runs/val/mmd-r4b-p0-logs
c=runs/val/mmd-r4b-p0-cpu-logs
channels=(r0_1280 r1_1024 r1_1280_flip r1_1408 r1_1536 r1_tiles_2x2 r1_tiles_3x3
          soup_r0_r1_1024 soup_r0_r1_1280 b2long_1280 soup_r0_b2long_1024 soup_r0_b2long_1280)
files=(--file "$g/job.log" --file "$g/exit_code.txt"
       --file "$r/soups/soup_r0_r1.json" --file "$r/soups/soup_r0_b2long.json")
for stage in preflight prepare_soup_r0_r1 prepare_soup_r0_b2long "${channels[@]}"; do
  for logname in stdout.log stderr.log exit_code.txt; do
    files+=(--file "$g/$stage/$logname")
  done
done
for channel in "${channels[@]}"; do
  files+=(--file "$r/candidates/$channel.json")
done
for stage in scored scored-fusion-followup; do
  files+=(--file "$c/$stage/job.log" --file "$c/$stage/exit_code.txt")
  for logname in stdout.log stderr.log exit_code.txt; do
    files+=(--file "$c/$stage/score/$logname")
  done
done
python3 sync_windows.py pull --missing-only "${files[@]}"
```
