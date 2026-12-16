# AIC 公开路线交叉审计 C：宽屏原生输入与 CAA-SAHI

**裁决：不移植公开 CAA-SAHI；保留一次源码前置核查后的、等像素原生宽屏反证。** 不改变、扩大或拖延已独立确认的固定窗 K；不新加计算，不查看 1000 图公开竞赛测试输入、数据标签、权重或其他队伍的预测。

## 1. 实际运行：这不是原分辨率切片

基于公开 [Air 仓库固定提交 984c1bd](https://github.com/Air-0000/AIC2026-multimodal-detection/tree/984c1bd7106d749510f6d839d0b29c87dd31ca69) 的执行代码，而不是只按 README 的模块名推断。

| 检查 | 当前公开代码所做 | 能吸收什么 |
|---|---|---|
| 入口 | [eval 分支](https://github.com/Air-0000/AIC2026-multimodal-detection/blob/984c1bd7106d749510f6d839d0b29c87dd31ca69/vendor/DEIMv2/engine/deim/deim.py#L499-L507)仅在输入已为 640×640 时打开，普通 internal TTA 优先返回。 | 若生产形状是宽屏，或仅存在配置标志，不能说 CAA 已执行。 |
| 样本 | [CAA 内部前向](https://github.com/Air-0000/AIC2026-multimodal-detection/blob/984c1bd7106d749510f6d839d0b29c87dd31ca69/vendor/DEIMv2/engine/deim/deim.py#L565-L600)把已下采样的 640×640 张量横向双线性扩到 640×1152，截取 [0,640) 与 [512,1152) 片，与原图并行 3B。 | 增加网络观察方式与横向解压，不找回 640 横样本之前丢失的高频；可能改变宽高先验、上下文、位置及 query 竞争。 |
| 回流 | [筛选、坐标与排序](https://github.com/Air-0000/AIC2026-multimodal-detection/blob/984c1bd7106d749510f6d839d0b29c87dd31ca69/vendor/DEIMv2/engine/deim/deim.py#L599-L656)接缝附近 25px / 横向宽度过滤，按 x、w 变换合并，P0 专用 argmax ID 7/8/11、sigmoid 最大类分后类别 NMS .65，裁为固定 query 数，不足负 logit/零框填充。按官方顺序，ID 7/8/11 是 ball/light/tricycle，注释写法不同。 | 不是只改输入，不能将效果归为新增空间信息；保留/遗弃特定类与候选预算均会改 AP。 |
| 默认生产 | [deploy 关闭分支](https://github.com/Air-0000/AIC2026-multimodal-detection/blob/984c1bd7106d749510f6d839d0b29c87dd31ca69/vendor/DEIMv2/engine/deim/deim.py#L729-L732)，[现代 predict](https://github.com/Air-0000/AIC2026-multimodal-detection/blob/984c1bd7106d749510f6d839d0b29c87dd31ca69/scripts/inference/predict.py#L56-L79)也主动关闭。 | 不把存在的旧实现当成现主线收益；不从外部权重重做。 |
| 真宽屏 | [公开 clean 配置](https://github.com/Air-0000/AIC2026-multimodal-detection/blob/984c1bd7106d749510f6d839d0b29c87dd31ca69/vendor/DEIMv2/configs/deimv2/aic_clean_baseline_v1.yml)采用固定 1440×2560，并训练适配；[旧 V23 文档](https://github.com/Air-0000/AIC2026-multimodal-detection/blob/984c1bd7106d749510f6d839d0b29c87dd31ca69/docs/03_architecture_designs/SOVEREIGN_V23_DETAILED_TECHNICAL_SPEC.md#L103-L143)描述 1152×2048。 | 对 16:9 源图保持比例，但不是任意比率自适应，也不是同权重、等像素、只变取样的对照。 |

## 2. 强证据、负对照与不可辨识的收益

- [公开迭代记录](https://github.com/Air-0000/AIC2026-multimodal-detection/blob/984c1bd7106d749510f6d839d0b29c87dd31ca69/docs/02_collaboration_and_specs/AIC_FULL_CONVERSATION_CHRONICLE.md#L146-L167)记过 V9 的 57.41→57.73，后值是 CAA、锐化及置信过滤的**合并值**。另一次近邻比较 57.29→58.10 支持曾经存在可用多视图配置，但版本/其他机制并存，旧文档类门也与当前源码不同。没有看到作者在相同 parent、split、CAP、排序及像素预算下单独识别原生空间收益。
- [V25 200图 COCO 对照](https://github.com/Air-0000/AIC2026-multimodal-detection/blob/984c1bd7106d749510f6d839d0b29c87dd31ca69/docs/MODEL_RECORDS.md#L941-L957)：原 .8806，朴素 tile/stretch .8120，水平翻转+NMS .8893，单置信门 .8813，翻转加门 .8899。翻转未增加原始光学信息，早期切片负例也不是 K 的反证；相反说明取景、置信和去重必须公平比较。旧数据/成熟度及 COCO 分数不外推至 H600 或线上。
- 该仓库还把某些评估器称为官方；[其实现](https://github.com/Air-0000/AIC2026-multimodal-detection/blob/984c1bd7106d749510f6d839d0b29c87dd31ca69/scripts/eval/official_competition_evaluator.py#L326-L392)采用 recall ≥ 网格，而我们 E05 合同为严格 >，还有数据与稳定同分顺序差异。绝不把外部数字与本任务 61.7 作差。
- [官方比赛网页](https://www.aicomp.cn/tracks/tracks-1/3700.html)与[正式赛题 PDF](https://www.aicomp.cn/wp-content/uploads/2026/04/%E9%9D%A2%E5%90%91%E5%9F%8E%E5%B8%82%E5%9C%BA%E6%99%AF%E7%9A%84%E8%A7%86%E8%A7%89%E5%A4%9A%E6%A8%A1%E6%80%81%E7%9B%AE%E6%A0%87%E6%A3%80%E6%B5%8B-1.pdf)区分 2000 张公开训练、多阶段未标注评测及最终榜；外部团队过往阶段、课程竞赛内部 H600、当前 Test1000 未建立素材同一性。预训练可用不意味着他队权重或测试衍生产物可用。仓库根未发现可继承的许可，[vendor DEIMv2 非商业许可](https://github.com/Air-0000/AIC2026-multimodal-detection/blob/984c1bd7106d749510f6d839d0b29c87dd31ca69/vendor/DEIMv2/LICENSE.md)不是整仓授权。报告只引用概念及执行语义，不复制代码。

## 3. 本地历史能证伪什么

- [主仓 R29 方案](https://github.com/luqie0106/multimodal-object-detection/blob/f6289452a72cd1396afdca45afb356f7be72dc63/docs/MMD_R29_astra_research.md#L122-L154)：原图裁预设 .625 四角窗。A 全四窗；B 按候选需求及 RGB 细节选两窗。补审同槽 H600 +.0886/+.1107 pp、区间跨零；独立新增票均负。它明确反驳视图当独立更多支持票的简单外推，而不是 CAA 的事后拉宽。
- [C-sparse 与 Z 的冻结历史](https://github.com/luqie0106/multimodal-object-detection/blob/1db42c4/research/z_roi/PROTOCOL.md#L7-L15)：过去对象自适应重检原图，仅在融合前新增 AP90/95 涉及 1/0 个 GT，失效也有上游证据不足，不可全归咎于末端过滤。Z 本轮 STOP，没有授权再选比例。
- [K 独立成熟确认](https://github.com/luqie0106/multimodal-object-detection/blob/9c4622fdefe660a0687fd5e9c87294cff3a5f8d4/research/z_roi/K_MATURE_RESULT.md)：成熟 RGB ECDet 单父候选最近固定角窗，原图先裁、局部真正保留横向采样、人工边过滤、统一同槽不加票，三族锁定 H600 +.275 pp，95% [.078,.508]，AP90/95 只 +.031/+.046 pp。没有理由让 CAA 或宽屏新假设占用先行 K 的队列/生产流程。
- [ECDet 1280² 历史](https://github.com/luqie0106/multimodal-object-detection/blob/dd5779726b18fc12e4bfe08764fdce949613e80c/research/ecres1212/README.md)单模 -0.805 pp、P13 -0.028 pp，已否决简单“更高方形分辨率更好”。这同时改变像素预算、采样密度和位置网格，没有检验**同像素**重新分配横纵样本。RF 既有推理已使用短边和长边上限的矩形路线，避免误把保宽泛借为新的 RF 机制。

## 4. 后备的最小反证，不是授权

只在静态审核证明本地 ECDet 可保持真正的矩形张量、P3/P4/P5 实际网格、位置编码、anchor identity 及有效像素处理时，再报**一个**开发比较。保留 F₀ 1024² 原生整图，对已封存 B700 同一合法 A700 模型增一条单视图、近等像素、原图输入直接保比的矩形整图；对于原始 16:9 图，768×1376 计算画布约为原像素数的 100.78%，有效图约 768×1365。按每图记录实际比例、padding 是否被识别、默认 Anchor 是否按实际 H/W 创建，严格逆变换和取有效域。若模型丢弃 mask、锚格/位置硬写死或需要另训，立即静态阻断，不冒充纯形状 A/B。

不改阈值、候选回流、全局同分顺序、每图容量、WBF、其他成员或旧评分器；不拼第二票，不与 K 或其他 TTA 联用。主结果应包含单模和固定三族正式 AP、AP90/95 独有匹配及损伤、同场景配对区间；即使过门也只能归因于“近等像素矩形输入策略”，不能拆出采样、训练分布和位置编码各自的贡献。需要时另发一页工程/预算审批，不跑首图，不读取 H600 或 Test1000，不占现生产服务。
