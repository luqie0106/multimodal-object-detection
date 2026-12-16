# 占据监督 B：独立准入审查，只读

依据 [7b58c09 §五 B](https://github.com/luqie0106/multimodal-object-detection/blob/7b58c097bf9b272c55c19e7f9dd54546113d27a5/research/landscape_astra_20261216/README.md#L97-L105) 与 [f2fb779 交叉审查](CROSS_AUDIT.md)，遵守 [origin/main 的 AGENTS](../../AGENTS.md)。未读取图像、逐对象标签、候选或缓存内容，未连天选执行、未获配额或动队列。本报告的新增门只用于未来报价和否决，不改原 B 假设或正在运行的 A、G05、Dense、RF。

**裁决：保留 B 为候选；当前卡在训练侧教师许可与可用像素资产，不申请 T/P。** 如能澄清许可，最值得先批一次 A700-only 支持审计 B0，失败即停，成功也只提交训练评审。无独立短期涨分证据，不替换原比赛包或夜间任务。

## 它究竟新在哪里

| 机制 | 给学生的目标 | 区别与不能声称的事 |
|---|---|---|
| 本案 B | 由同一训练 RGB 和两个 GT 框提示产生一致的框内前景/背景位；只给 HybridEncoder 附加训练任务，推理去头 | 相同矩形可以有不同空间占据，例如车轮间孔洞、细杆旁背景。老师可产生矩形无法表达的目标；新的是监督接口和预训练先验，不是新物理观测、人工真掩码或可见范围真值。 |
| SAM33/HS/两代 SAM、V-STRIP/J | 改推理后坐标、席位，或模型取样时读视觉信号 | B 不用老师矩形、极值、候选打分或推理教师。SAM-G1 原框全替换 P2 约 −12.58 pp 与逐实例几何 Oracle 正向，只说明存在也丢失过几何信息，不能证成框内像素监督；旧两代协同也未过门。 |
| 原生低 IoU/高 IoU 损失、Dense、KD、Depth | 仍是框参数或加多处框位匹配；或教师 query 响应；或新输入编码 | B 不改 GT、matcher/FGL/DDF、DN、中文类别权重、有效训练步或部署信息。相比已有响应蒸馏是不同任务，但伪标签也可能把老师偏差传给学生。 |

[实际 ECDet 配置](../../docs/evidence/c3r-20261214/cfg/ecdet/ecdet.yml#L15-L82) 的 criterion 只有 MAL、boxes、local，不等同于现有分割监督。[Mask R-CNN](https://arxiv.org/abs/1703.06870) 给出并行检测与分割任务的工程先例；[BoxInst](https://openaccess.thecvf.com/content/CVPR2021/html/Tian_BoxInst_High-Performance_Instance_Segmentation_With_Box_Annotations_CVPR_2021_paper.html) 用框投影和局部颜色亲和表达弱监督，[BoxTeacher](https://openaccess.thecvf.com/content/CVPR2023/html/Cheng_BoxTeacher_Exploring_High-Quality_Pseudo_Labels_for_Weakly_Supervised_Instance_Segmentation_CVPR_2023_paper.html) 强调伪掩码质量与噪声容忍。这些研究主指标是 mask AP，不是这条 700 步学生训练的高 IoU box AP。SAM 的可变提示稳定性不等于掩码质量校准。

## 许可、资产与可识别性

- [SAM-G1 历史回执](../../docs/evidence/full-production-20261213/sam-g1-preflight.json) 指向本地 `weights/sam2.1_hiera_large.pt`（898,083,611 B；SHA `2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318`），官方代码 `2b90b9f5ceec907a1c18123530e92e794ad901a4`、原 Hiera-L、BF16；[Apache-2.0](https://github.com/facebookresearch/sam2/blob/2b90b9f5ceec907a1c18123530e92e794ad901a4/README.md#license) 是代码与权重许可，不是赛规。[赛事说明](../../docs/COMPETITION_REQUIREMENTS.md#4-竞赛约束)限定官方数据及离线训练推理；[历史许可](../../docs/MMD_Full_production_20261213.md)只确认一次本地后处理。应明确训练教师与训练导出成品的覆盖范围，不能将旧后处理许可外推。未在线核验 TX 文件仍存在；若现成身份缺失或许可不明即停，不临时下载替代老师，不请求在线 API。
- [旧提取器](https://github.com/luqie0106/multimodal-object-detection/blob/411f0f1058f67a08d32a6c5e06c70d61ec6dc8e4/research/sam_geometry_20261212/extract.py#L45-L125) 明确在设备上丢弃逐像素掩码，保留框、面积/稳定性/连通域等统计。不同图域、不同检测框提示下的 H600/Test 缓存不能还原 B0 所需的 A700 双提示像素。旧代码、权重和规则可复用，**未发现可复用的 A700 真实二值对齐缓存**。
- 双提示同一个老师、同一图、同一中心，容易错而一致；排除两张空掩码或零并集，拒绝以双空充稳定样本。被遮挡的部位可能被老师标背景，比赛框仍包含其预计范围；破坏潜在用途的不是单纯低 mask IoU。排掉其他 GT 重叠像素消除了同一位置的冲突，却正好放弃接触处的辨识证据。单通道 PixelShuffle 头也不是一个实例分割器；不能宣称教会了对象归属或检测新物体。未见独立像素 GT，不能用 B0 质量读数宣称前景正确。
- 只匹配原 [A700 SHA](../../docs/evidence/c3r-20261214/fa/receipt-compact.json)，700 图/318 场景/5,093 GT；训练标签索引由 (image_id, 原 GT id) 绑定，严格用真实 C 的 flip 事件同步。对称框时不能从坐标猜 flip。源提示先原图裁边后同心扩大，再按 SAM-G1 的右下像素约定映射一次；[原规则](https://github.com/luqie0106/multimodal-object-detection/blob/411f0f1058f67a08d32a6c5e06c70d61ec6dc8e4/research/sam_geometry_20261212/common.py#L119-L134)只作用提示，不再改相同 GT 或缓存的原图掩码。结合 [C 源码](https://github.com/luqie0106/multimodal-object-detection/blob/c4a22ab4846fd0f752a6faa859135b110ecdab92/research/native_information_r2/execute_paired/train.py#L123-L208) 保留同图序/增强、样本摘要、已证冻结单路；Teacher 看不到 B700、H600、Test、生产预测或榜单。B700 只在推荐配方完全锁定、权重训练结束时由独立只读 grader 评价；训练和早停不读取 B。

## 最小止损，均未获执行授权

1. **先申请 B0 仅用训练图，不申请训练。** 在许可确认后，若希望先无 GPU 排除，先从 A700 盒标计算精确或保守上界：裁边、1024 像素中心投影、排掉已知另一 GT 后，可监督像素总量至少 32 才可能满足正负各 16；份额不能从矩形推断。仅检查以此上界能否达到原样本门；预算 ≤2 核分、3 分墙、1 GiB、零 GPU。不因通过这个宽上界推断老师可靠。
2. **B0 真分割一次。** 走原 B0 的 A700 冻结图序，前32图同时算在正式缓存与预算；先结合读图、一次编码、两提示解码、逐对象掩码实践及关账留 ≥20%，估总 GPU/CPU/盘超即停。只有原双提示 IoU≥.85、稳定框内、他框排除、正负都≥16 且少数像素≥10% 方可入库；只在完整 A 按原 ≥1,000 GT、≥100 场景、≥6 类至少30、原图中桶≥400 判通过（中桶定义须在结果前写明为冻结的原图面积分层）。报告按类/原图面积/场景、接触重叠率、矩形被裁边及失败原因的分母和通过率，区分遮挡未知，不根据统计删类、换老师或加提示。原预算 **GPU12 分、CPU24 核分、墙20 分，主存≤8/reserved≤5 GiB**；新增盘可放 ≤2 GiB B0（5,093×1024²×2 硬 bitplane 约 1.24 GiB，不能保存全图浮点 logits）。旧 SAM-G1 600图整段约 361.75 s、reserved3.65 GiB，只是预估参照，不能按提示数做线性计费。
3. **若 B0 通过，才申请原 T→P。** 未改原 700 更新、F₀/C 对照、97.5% 场景配对区间、.90/.95 安全及三族净新增门；不补跑 C，不做新参数。原 P 的带内乱序保留占比但破坏平滑/任务难度，胜 P 只能排除一种中心先验解释；须同时胜原生 F₀ 和 C，且有 ≥10 场景的独有定位实际兑现，才能保留**这套辅助对应关系有用**，不能设为像素真值或纯定位机制的独立因果证明。全 B 仍遵循原 **29 GPU 分/65 CPU核分/48 服务分/8+5 GiB/4 GiB磁盘**，无额外臂，任何预算、许可、身份、支持或 AP 门失败即停。通过也不碰 H600/Test，不接生产、不自动录入 FIFO。
