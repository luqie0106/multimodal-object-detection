# MMD R37 子研究：C4 / C5 及 CNN 强亲本复核

日期：2026-12-03。负责人范围：Objects365→COCO 的 DEIM-D-FINE-X（C4）、RT-DETRv4-L teacher-free（C5）及可替代 CNN 亲本。只做源码、历史记录与公开一手资料核查；没有运行训练或检测器 smoke，没有初始化 CUDA，没有读取 Test1000。

## 结论

**技术上，C4 是当前 C4/C5 两条里更值得考虑的一条；但训练前要先按赛事规则解释已发布权重的预训练谱系。** C4 的 DEIM-D-FINE-X O365→COCO 发布物已在 R28 实际下载并完成 CPU 权重结构检查，信息来源明确、接入路线已有准备。它不是本轮新训实证。直接取 O365 图片/标注再训练明显触及“只可使用官方训练集”的规则；现有规则没有单独说明已发布外部预训练权重的待遇，因此不能把该限制自动等同为“已发布 O365 checkpoint 一律违规”，也不能把文件可用等同为比赛批准。C5 类似地要核对公开学生训练 lineage 和赛事权重规则。

若相应已发布权重按赛事规则可用，**技术优先顺序是 C4 > C5**。C4 的 O365 检测监督能带来清楚的新信息源，预计训练预算约25–40h、5–7GiB（R30规划估值，未在此复测）；C5成本约≤36h、4–6GiB（R30预算估值，未有整轮测速），主要增加 DINOv3 蒸馏后的表示初始化，新增互补价值较弱。若主办方解释为只许官方训练集起源的权重，两者均不投入。这里是技术排序与合规未决项，不要求另设一项未授权的 CPU 大模型测试。

这次复核将 R30 的“许可就绪即可优先”更新为：**C4 可列为条件优先候选，但使用已发布的 O365→COCO 权重前，需按规则解释预训练权重是否等同外部数据扩充；C5也需核对 COCO 检测 checkpoint 和 DINOv3 自监督来源。** 规则文本没有规定必须取得主办方书面批复；这是当前证据未覆盖的规则判断，不额外创造授权程序。

## 当前亲本池和 MMD 实证

- [已有实证] 主分支当前 HEAD 为 `8901215`；正式最佳 V16 线上 59.1%，V16 冻结配方包含 12 路 YOLO、RT-DETR、旧 DEIM、RF、R6 D-FINE-L RGB+IR、R7 DEIMv2-L RGB+IR，以及 R28 DEIMv2-X RGB。X 权重4；R6/R7分别以0.5进入提案池且参与 RealCredit 作证。见 [R31/R32 结案](MMD_R31_R32_final_report.md)。
- [已有实证] teammate 的 R31 报告记录：Cross 候选 H600 58.915378%，较 V12 +0.364641 pp；加入两路 RGB+IR parent 后折外学习头增量另有 +0.401391 pp。该证据支持真实 IR 亲本有融合价值，但不是本任务新模型的独立预测。
- [已有实证] teammate DEIMv2-L RGB+IR 1024 单种子、V10 代理中，新增源的 H600 边际约 +0.25 pp；替换旧 DEIM 槽位仅 +0.17 pp（Best）或 −0.09 pp（Final）。该源在 AP95 较弱，且与 RGB 对照配方不匹配。它提醒我们：新亲本的价值要由固定融合边际决定，论文总 AP 或单模点值不足以证明实用增益。
- [已有实证] R34 当前从官方 COCO DEIMv2-X 初始化，在完整 Train2000 上训练，替换 V16 第19个提案槽位。R34 完成前没有其最终边际；即使 R34 有收益，也不自动证明另一个 DINOv3 ViT 系亲本会互补。
- [源码核查] main 已有 D-FINE 与 DEIMv2 训练、候选导出、加载和提交链；队友分支亦有 RGB+IR D-FINE-L 的独立模型输入、同步增强和训练实现。再引入一个 HGNetv2/D-FINE 风格网络的主要成本会在资产迁移、候选导出和固定 V16 重放，而不是从零写整套框架。

已读材料：`docs/MMD_R30_astra_research.md` 的路线、成本与最终附录；当前 `r28_deimv2.py`、`mmd_r28_deimv2_x.json`、`r34_x_full.py`；`docs/MMD_R31_R32_final_report.md`；队友 ref `origin/route2-teammate` 的 DEIMv2-L RGB+IR 1024结果；`origin/research/r31-codex-route2` 的 V12复现与迁移审计报告。父代理已核验三 refs 与远端一致，本任务未 fetch 或改动队友分支。

## C4：DEIM-D-FINE-X Objects365→COCO

**论文证据。** D-FINE 以细粒度分布回归、逐层细化及定位自蒸馏为主要定位机制。官方论文报告 D-FINE-X COCO AP 55.8，O365 预训练后再 COCO 微调为 59.3；D-FINE-L 对应 54.0→57.1。这是外部 benchmark 证据，不是 MMD 预期涨幅。来源：[D-FINE 论文](https://arxiv.org/abs/2410.13842)。

**本项目资产证据。** 精确候选为 **DEIM-D-FINE-X**：R28实际取得 `deim_dfine_hgnetv2_x_obj2coco_24e.pth`（252,173,726 bytes，SHA256 `f240a1128280eb6ce0fff911e8811a8dff669e18be25f5160db7b4263452277d`），`weights_only=True` 的 CPU 读取通过，共1441 state tensors/62,896,878元素。它是先用 D-FINE 的 Objects365 checkpoint，再由 DEIM 在 COCO 微调24轮后的发布物；不是365类 O365-only 模型，也不是DEIM从零做O365预训练。R28记录精确配置 `configs/deim_dfine/object365/deim_hgnetv2_x_obj2coco_24e.yml`，HGNetv2-B5、384宽 encoder、6层decoder，使用ReLU配置。DEIM论文报告该模型COCO 59.5 AP；R28实际准备、CPU读权与配置核验是已有证据，不代表本轮复核过GPU迁移。来源：[DEIM论文 §4.5 / Table 8](https://arxiv.org/html/2412.04234v2)。R30规划 Train1400/1024/b1 约25–40h、5–7GiB。上述成本未在此复测，也不能保证8GB卡在当前目标密度及增强峰值下通过。

**融合判断。[推断]** 它用 CNN/HGNetv2 产生局部空间表征，和 V16 的 DEIMv2 ViT-X 差异真实；但与现有 R6 D-FINE-L 共用 D-FINE 定位机制/同类 HGNetv2 主干，而且 R6 已是 V16 有效成员。因此新增互补性来自 X 级容量和 O365 检测标签覆盖，不是新定位损失或新架构原理。R34 X 的补充无法替代这项信息源，但会抬高最终的边际准入基线。

**合规复核。** `docs/COMPETITION_REQUIREMENTS.md` 禁止扩充外部数据，因此直接下载O365并继续训练不符合当前文字边界。Rules 未单独定义“已发布权重是否也算扩充外部数据”：应把这件事与直接用外部数据分开记录为**未明确**。Objects365官方页面称数据限学术目的；标注和网站为CC BY 4.0，图片版权不归数据集方且受Flickr条款限制，数据方不允许再分发图像。[Objects365官方数据页](https://www.objects365.org/download.html)。D-FINE维护者对其 O365来源 `_obj365` / `_obj2coco` checkpoints 说明不能按 D-FINE Apache 商业许可视作清权，且需遵循相关数据权利方条款；[官方 issue #357](https://github.com/Peterande/D-FINE/issues/357)。这份回复谈的是商业许可，而当前赛事是课程竞赛；它不能单独推出“竞赛用途禁止”或“必须另行申请”，且对象是 D-FINE 发布的 checkpoint，不自动替代 R28 那份 **DEIM-D-FINE-X 派生发布物**自己的条款。R28确认的 DEIM 发布权重授权范围尚未从权重包/主办方处独立确认。**因此技术上 C4 条件优先；训练数据规则解释和该精确发布物许可均保持未决，不把这两项写成已被否决。**

## C5：RT-DETRv4-L teacher-free 迁移

**新外部核查。** 现行官方仓库 [AIMIA-PKU/RT-DETRv4](https://github.com/AIMIA-PKU/RT-DETRv4) 的 L 配置 `__include__` D-FINE-HGNetv2-L COCO config，加入冻结 DINOv3 ViT-B/16（LVD-1689M）教师及 Deep Semantic Injector；公开 COCO AP为 S/M/L/X = 49.8/53.7/55.4/57.0。RT-DETRv4-L 的 AP75 为60.3。D-FINE-X COCO-only AP为55.8、AP75为60.2；COCO AP几乎相同，故C5的理由应是不同预训练/蒸馏状态，而非宣称检测基准更高。来源：[RT-DETRv4 官方实现和模型表](https://github.com/AIMIA-PKU/RT-DETRv4)、[RT-DETRv4 论文](https://arxiv.org/abs/2510.25257)。

官方仓库配置使用 DINOv3 ViT-B/16 `LVD-1689M` teacher；论文实验使用 COCO 检测标注训练学生并蒸馏该教师特征。Teacher-free 微调可以省去在本地再次建教师和蒸馏，但不会改变发布 student 的数据 lineage，也不是完整复现 RT-DETRv4。代码仓库 Apache-2.0；Meta 对 DINOv3 code/weights 使用独立 DINOv3 License。DINOv3 模型卡说明 LVD-1689M 来源为网络图像；Meta 条款允许在其 IP 权利下使用和修改材料，同时由使用者承担使用及输出适当性的判断。来源：[DINOv3 LICENSE](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md)、[DINOv3 model card](https://github.com/facebookresearch/dinov3/blob/main/MODEL_CARD.md)。这是外部权重许可与赛事数据规则两个问题；规则没有明确外部预训练权重定义。

**迁移路径与未做的清单核查。** R30固定commit的 `det_solver.py` `load_tuning_state()` 支持从 checkpoint 的 `ema.module`（若无则 `model`）择一读取，按目标模型状态逐键只匹配相同名称、形状，再 `strict=False` 加载；其 `_adjust_head_parameters()` 会依 `obj365_ids` 做源类别head映射。这证明仓库有“加载模型权重、丢弃优化状态后微调”的代码路径，不证明 RTv4→MMD 精确匹配数已测。直接沿用内置 `obj365_ids` 不安全：MMD 12类顺序和COCO/Objects365类别索引不同；必须按 MMD 语义显式映射明确共类（如person、boat、bicycle、car、sports ball、traffic light），其他类别重新初始化或经可审计映射后再加载。已发布权重没有在 R30 中下载，因此 backbone/encoder/decoder/box head 的逐键匹配数量、类别行映射和投影层处置都**尚未CPU实测**。Teacher-free实现还须从solver setup删除teacher实例化，并从criterion/config关闭 `loss_distill`，否则配置仍会建教师或保留无实际作用的蒸馏loss。精确检查点权重SHA/许可和实际state transfer是后续准入项，不是已通过事项。

**机制和互补性。[推断]** RT-DETRv4 的在线新机制是 DINOv3→student 特征蒸馏，但部署模型仍是 HGNetv2/D-FINE 路线；V16 已包含 D-FINE-L 和 DINOv3-S+ DEIMv2-L/X。相对R6，潜在新信号主要是 DINOv3-B 的蒸馏配方，架构亲缘强，融合互补预期弱于 C4 的 O365监督。R30 的源码探针还发现固定版本 GAM 参数梯度匹配依赖 DDP 参数名前缀，原样非 DDP 单卡统计为0%；C5 teacher-free 不需要 GAM，若以后选在线蒸馏才须修并复测。R30 对 teacher-free 完整训练预算约≤36h、显存规划4–6GiB；仍无整轮测速和本机准入证据。

**赛事数据边界。[未决]** 公开 RT-DETRv4-L student 的 upstream lineage 使用 COCO检测标注和 DINOv3外部图像；竞赛要求明令不扩充外部数据，却没有说明发布预训练权重边界。不能由此直接认定该预训练权重违规，也不能视作已经批准。若只允许现行项目已有的 DEIMv2 COCO 权重作为初始化，技术上可做的迁移就会变成其他已用初始化，不再验证C5新初始化贡献。

## 新路线检索与停止理由

本轮额外核查 DINOv3 / RT-DETRv4 的官方实现与许可、D-FINE 模型定位和 Objects365 权重的维护者澄清；对照了现行 V16 组合及队友 RGB+IR D-FINE 结果。D-FINE 的优势来自定位分布细化、RT-DETRv4 的额外机制是 VFM 特征蒸馏。两项机制都已有 V16 中的相邻成员（D-FINE、DEIMv2）。更强外部 COCO/O365成绩本身无法回答 MMD 融合增量。进一步铺开 OWL/开放词汇模型、Grounding DINO、LVIS/O365 大模型或未标注 web 图像预训练，会引入更明确的外部数据/标签谱系问题，且无法绕开赛事门槛；不应为“新名词”继续长列候选。

没有找到同时满足以下条件的新 CNN 检测器：有官方可复现且与现有 HGNetv2/D-FINE 显著异构的检测初始化、MMD/相邻模态的增益证据、赛事预训练规则已明、单卡8GB和30–50h可执行。**技术决定已足够：合规解释允许发布预训练时，条件优先做 C4；否则本轮停止 C4/C5。** 无需另加 CPU 大模型训练；当 C5 成为实际选择时，需用已准入 Windows 环境做 checkpoint 逐键审计和少量 CPU loading smoke，再决定GPU。

## 决策表

| 候选 | 新信息与定位 | 对 V16 的融合价值 | 8GB / 30–50h | 外部数据/权重状态 | 决策 |
|---|---|---|---|---|---|
| C4 DEIM-D-FINE-X O365→COCO | 已准备的O365检测监督转移；DEIM论文COCO 59.5 AP | CNN与ViT异构，但和V16 R6 D-FINE-L同定位系；容量/O365信息有机会新增 | R30规划5–7GiB、25–40h；精确资产已CPU读取，未做本地目标迁移准入 | 直接O365训练受“禁止外部数据”限制；已发布权重规则未定义；DEIM派生权重许可未独立确认 | **条件技术首选**；依现有规则解释预训练checkpoint再决策，不要求额外书面批准流程 |
| C5 RT-DETRv4-L teacher-free | DINOv3-B蒸馏后的HGNetv2/D-FINE student；COCO AP/AP75 55.4/60.3 | R6架构/监督高度重叠，另已有DEIMv2 DINOv3；主要差异是蒸馏初始化 | R30规划4–6GiB、≤36h，整轮速度、MMD迁移及逐键数未测 | 学生lineage包含COCO检测训练+DINOv3外部图像；赛事预训练权重定义未明 | 技术次选；需作自定义类映射和CPU加载审计 |
| D-FINE-X COCO-only | 保留D-FINE定位机制，不带O365检测标签的官方COCO checkpoint | 跟V16 R6同源更高，缺少新检测信息 | 类似C4，未在本任务准入 | 权重不带O365，但外部COCO预训练是否允许仍需按赛事规则解释 | 不是自动合法的替代 |

所有训练预算均沿用 R30 的规划估算，不是本轮实测；不推断 MMD AP 增量。本报告新增的“已核实”仅指公开一手来源及 repo 记录，不包括授权结论或实际检测收益。
