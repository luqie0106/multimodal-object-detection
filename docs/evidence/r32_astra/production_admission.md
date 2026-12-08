# R32 Astra｜RealCredit / Cross 的规则与生产资产准入

**2026-12-02，结论：暂不能在队长 Windows 从原图生成 R6 Best / R7 Final 亲本。** 两个亲本的精确身份已锁定，训练方记录了服务器上的原文件；队长 Mac / Windows 已有的是 H600 候选，未在核查范围发现匹配的权重。队友分支有可核验的原生前向与 H600 导出源码，但未找到面向无标签输入、已验收的双亲本生产入口。Windows 的 RealCredit 全量头则已核实存在。上述缺口同样阻断无学习头的 Cross。

## 1. 课程赛规则：哪些有原文支持？

权威来源是本次[课程赛 PDF](../../跨校竞赛说明.pdf)，9 页，SHA-256 `d55bef9b7906fdd002cdfcd3dcfe71cceb7388f83f22d9fea1e30538d4cc84f2`。本次用 PDFKit 核读原件；[文本转录](../../跨校竞赛说明.txt)便于定位。三项判断如下：

| 问题 | 直接证据与适用边界 |
|---|---|
| **可否训练二阶段排序头？** | **有肯定的算法类型依据。** 附件 1 §四（一），pp.4–5：「本赛题对算法类型不做严格限制……也可以结合其他机器学习算法」。§八（二），p.7 只允许官方训练数据。H600 是从官方 Train2000 自划的 600 张，不是赛事测试集。用其官方 GT 训练离线树模型、冻结后用候选特征自动排序，与这些条款相符；PDF 没有单列批准 RealCredit。部署时不能读取 GT、重训或人工改框。[训练代码 L150–178](../../../r31_astra.py#L150-L178)分别生成场景折外结果和全 H600 部署头；59.316770% 是前者，不是后者独立测试成绩。 |
| **可否使用公开预训练权重？** | **有用户确认记录；没有查到主办方对权重的明文例外。** p.7 原文「参赛者仅可使用赛事官方提供的训练数据集，严禁私自扩充外部数据」，没有说公开 checkpoint 是否属于该限制。Windows `weights/pretrained/rfdetr/compliance.json` 的实件是 `approved: true`、`lineage: DINOv2 LVD-142M + official COCO`，证据原句为 “2026-11-27: User confirmed that publicly available pretrained weights are permitted by the competition rules, including RF-DETR official pretrained weights.” 这是项目采用公开预训练的依据，不是组织方函件，也不是对 R7 DINOv3 谱系逐项批准；Git 中的 [RF 模板](../../../mmd_r12_rf_compliance.template.json)不是该实件。R6 用官方 D-FINE-L COCO 初始化（SHA `f1d76b20…19303d78`）；R7 是 DINOv3 骨干的官方 DEIMv2-L COCO（SHA `c0d0f45f…5646163`）。不要把「COCO 检测初始化」写成仅用过 COCO 或从零训练。代码/权重许可证亦不代替赛规。 |
| **可否异构集成？是否每个成员都须三模态？** | **课程 PDF 不禁止集成，也未逐项放行。** pp.1、3–4 要求最终算法利用 RGB、IR、Depth，并正面处理标签/模态噪声；pp.4–5 鼓励新的融合方法。未见限定单模型、成员数量、WBF 或要求每个子模型都读取三模态的条款。R6/R7 自身只读取 RGB+IR，必须按包含深度分支的完整系统说明，不把它们单独当作三模态方案。p.7 限制的是**每张图最终最多 100 框**，不是候选或成员数。[项目交叉评审](../../MMD_R27_cross_review.md#L167)亦记录用户要求按本课程赛口径，不套用另一赛事的集成禁令。历史平台收件/得分本身不构成政策答复。 |

附件 1 §八还明确要求本地离线可完成训练与推理、不得调用在线服务/API、测试集仅用于自主预测，不得训练、标注、篡改或泄露。本次在本地来源中未发现高于上述 PDF 的正式补充条款。若队长需要组织方级别的确认，可一次书面说明“官方训练集内学习排序 + 含单/双模态成员的三模态离线集成 + 列明公开初始化谱系”，请课程方明确适用范围；无需以试榜检验规则。

## 2. 两个必须找回的文件

| 冻结亲本 | 训练方最后记录的原路径 | 原文件字节；SHA-256 |
|---|---|---|
| R6 **B Best**，D-FINE-L RGB+IR，640，`best_stg2.pth` 的 EMA | `/root/autodl-tmp/dfine_work/run_rgbir_s0/out/best_stg2.pth` | `510575830`；`48e2484819d3a431c47a401d34705f3e6ead46979191cfeb13491aae44738b39` |
| R7 **Final100**，DEIMv2-L RGB+IR，1024，完整 `epoch100.pth` 的 `ema.module` | `/root/autodl-tmp/deimv2_work/runs/deimv2l_rgbir_fuse_1024/epoch100.pth` | `526462158`；`0bacecc1eac8cc2c72ac5b018192ba633d7e344b59dcbce8bb478a5725ff02a6` |

身份来源：[R6 sidecar](../r31_astra/inputs/R6.json)、[R7 sidecar](../r31_astra/inputs/R7.json)、[冻结配置](../../../r31_astra_config.json)。文件大小、状态解释及保管地点取自本地 Git ref `origin/route2-teammate` = `52ce139d5852688437e17dd70fd576b82cb4567f` 下的 `docs/MMD_route2_rgbir_dfine_L_results.md` §2、10 和 `docs/MMD_route2_deimv2l_rgbir_1024_results.md` §1、3、7、9；可用 `git show <commit>:<path>` 读取。R6 明记 checkpoint 只在服务器，训练日志最佳轮与内部字段不一致，以文件哈希为准；R7 的 `last_epoch=99`、EMA updates=8800。不能替换为 R6 last/final、R7 Best97、同名 RGB 模型，或直接使用公共 COCO 初始化。R7 报告时服务器已关机；后续 R31 实际收到候选，**并没有由此证明 checkpoint 已随包转交或服务器现在可访问**。本次未连接队友服务器，也未独立读取这两份权重计算哈希。

**队长侧的实查（只读，非全盘取证）：**

- Mac `runs/research/route2-import/round{6,7}/` 有原生候选及 sidecar；`route2-assets.tar` 内 30 个普通文件均为候选/元数据。Windows `tianxuan` 项目根 `C:/Users/96451/projects/mmd`，`runs/research/mmd-r31-astra/input/round6/route2-dfine-rgbir-s0-bestAP.json.gz` 为 5,152,480 B，`input/round7/route2-deimv2l-rgbir-1024-final.json.gz` 为 4,963,012 B。两者分别对应 [R6](../r31_astra/inputs/R6.json) 的 180,000 行、[R7](../r31_astra/inputs/R7.json) 的 176,361 行；都是 600 图的预测，不是模型。`input/` 根部另有同名 R6 gzip 仅 2,350,080 B，不能代替 `round6/` 下的合格件。
- 对两个项目的 `weights`、`runs/{rgbdt,detect,research,ops}`、`external`（存在者）按模型扩展名、文件名、长度筛查，跳过数据/测试/提交、缓存、分片、预测及链接等目录。Mac 30、Windows 194 个模型文件，无匹配的大小；Windows 唯一同名 `epoch100.pth` 是 `runs/rgbdt/mmd-r15-deimv2-large-1400-20261129-003315-queue/epoch100.pth`，**521,382,850 B，旧 RGB 模型**。Windows 项目无 `tools/teammate`，也无训练方所述的 `D:/mmd-data`。这不排除备份盘、另一个账户或队友侧的副本。
- Windows `runs/research/mmd-r31-astra/models/RealCredit-full.joblib` **201,696 B**，本次就地计算 SHA-256 `de8913d3781816ebd0369246bd9c7cbafada08d15304b01ab189a5f2dff4fc78`，与 [R31 部署记录](../../MMD_R31_astra_research.md#L63)一致（scikit-learn 1.7.2 / joblib 1.6.0）。只读哈希，未反序列化。头不含亲本权重。

## 3. 源码能复用到哪一步？

以下行号均在上述队友 commit，而非 `main`。逐文件对 Git blob 算 SHA-256，R6 四个脚本、R7 三个脚本均与 `docs/route2_evidence/round{6,7}/source_sha256.txt` 相符。

| 亲本 | 可取得的精确源码 | 缺的生产能力 |
|---|---|---|
| R6 | `tools/teammate/{dfine_collect.py,dfine_rgbir_model.py,dfine_rgbir.py,train_rgbir.py,dfine_l_rgbir_b8.yml}`。YAML SHA `b28f1a584ab40a45a5aeb3c3d455fa8004a51ce5ce02a88312aa6bd6f9f54fce`。`dfine_collect.py:41–76,81–115` 注册 RGB+IR，载 EMA，deploy 模型和原生后处理，同名可见光/IR 直缩 640，拼 6 通道。 | 硬编码原版 D-FINE `src` 根、`inputs("holdout",…)`、必须 600 ID、输出固定 holdout sidecar。还需与训练相同的**原版 D-FINE** 及其配置 include 树；队友记录 `dfine_src.tar.gz` 哈希前缀 `d44c292aa6994743`，未在本次范围定位到精确归档。主线 DEIM-D-FINE 不等同；Mac 旧 R19 的 `dfine_collect.py` 哈希 `a3ffbd61…` 也非本版 `4c1f9f08…`。 |
| R7 | `tools/teammate/{train_deimv2_rgbir.py,deimv2_rgbir_model.py,dfine_rgbir.py}`；`docs/route2_evidence/round7/{effective_config.yml,provenance.json}`。`train_deimv2_rgbir.py:318–378` 严格加载 EMA，FP32，官方后处理；直缩 1024，RGB 在模型内做 ImageNet 归一化。上游 DEIMv2 `f005f50ce565e63f6c298feccb51901a98c3d035` 源树及 zip 在 Mac、Windows 的 `runs/ops/r15-research/deimv2/`；Mac zip SHA `cb9ad7c72b25ab22388c30631ded5a2ffaf54e897bdd421777d3a482923e5a9e`，与 [R15 源清单](../../../mmd_r15_deimv2.json)一致。 | `collect` 依赖 `cfg.val_dataloader` 的 COCO annotation / `targets` 来取图名和原尺寸，并要求与 H600 名单完全相同。训练方报告其 torch 2.1.2+cu121 上有一处 `torch._dynamo` 兼容修改，仅在服务器副本；不能据主线有上游源码就声称该环境或新入口已复现。 |

[R31 Astra](../../../r31_astra.py#L47-L57)和 [Codex Cross](../../../research/r31/README.md)从候选开始，不做 detector 前向；[R29 生产脚本](../../../r29_astra_production.py)是 V12/V13 的入口。稀疏的 top100 成品也不能还原 Cross 的 WBF 输入、前 200 提案或亲本支持特征。

## 4. 最短解阻路径（均未执行）

1. **先请队友回元数据，不传权重。** 在上述两个绝对路径核对 `stat` 字节数和 `sha256sum`；同时给出 R6 源包完整 SHA/上游版本、R7 兼容补丁及可用离线环境。若原机下线，先问快照/备份。只要有一个哈希不符，即不把该文件记为冻结亲本。
2. **授权后再决定计算地点。** 可将两个精确文件和缺少的源码定向送到队长受控离线机，或先让队友在原环境用官方训练集的固定小样本做前向一致性核验。无需转移测试数据、全套训练历史或公共初始化权重。没有 R6 时只有已研究过的 R7 Final1 可作为不同方案；仅禁用学习头时才是 Cross 的回退。两亲本都拿不到则保留基准，不用 H600 候选冒充新图的输入。
3. **在训练侧验收，再决定是否生产。** 将已核验的模型/后处理与 H600 专用 loader 分开，用显式清单、同名 RGB/IR 和原图尺寸导出；不需要 COCO GT，禁用 IR 置零/置换。固定 12 类、原生 top300、裁剪与顺序。先在固定 Train2000/H600 子集逐图比对预处理、原始行（类、坐标、分数、顺序，记录数值容差），然后验收 NMS .70、Cross 的双亲本 .5/.5、WBF .75、前 200、头的特征次序及最终 top100。通过后可由队长另行授权一次冻结生产；本次没有任何推理、测试数据访问、传权重或提交。
