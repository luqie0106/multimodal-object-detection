# 已有低分位置线索：先核可识别的类别机会，不改融合

两域分别冻结。B700 是 A700 训练 F/R/D 的场景外原生候选，只有这一个方向是 OOF；不用 A700 补反向。不做分类拟合或部署重标。H600 不参与选择、拟合、调阈值；只重读冻结 A 的成熟两池已发布 winner arrays、Mask CT（真局部语义）/CS（半幅错位）/F（原始）的冻结原生和正式 winner arrays。两池共享 H600，非独立重复。

固定 .50/.75 目标 IoU。B700 按已存有效 Top300 层区分无任意几何、几何都在原 .001 以下、只有合格错类（区分是否同类在 .001 以下）、同类仅在各源分数 Top100 外、至少一源 Top100 有同类。Top100 仅诊断，既非成熟真实入口也非 E05 一对一。预定 F 作锚；有合格 F 几何但无 F 合格正类时，看 HQA 同源 R/D 是否有与该锚 ≥.75 重叠的正确类。若该正确类自身却没有达到目标 IoU，且三源均无任一合格正确类过线，才记作**非重复、用标签验看到的候选级上限**：不是真识别、唯一实例或实际检测 TP。另列同位置错类竞争，防止把几何重叠自动当作可靠转移。

H600 仅用两池 A 同时未成真正 TP 的 GT，分别记旧原输入任意类缺几何、任意类有但无正确类、同类已有却没有消化。复用原 CT/F/CS 逐图实际原生和正式首选数组，记相同 GT 的增损、新145、双池同时有真 TP 的交集。CT 可能是增强分类、改善置信或可发布性，实际终端新增的同 GT 不证明源框坐标继承。全 H600 旧 TP 代价也单独登记。无新模型、无 E05 计算、无复现融合、无 Test1000/GPU。

历史查重：[签名边界 454a3cc6](https://github.com/luqie0106/multimodal-object-detection/commit/454a3cc6) 只测边方向、不给可部署分类器；[区域语义 ce20d604](https://github.com/luqie0106/multimodal-object-detection/commit/ce20d604) 在 GT/近邻内部提教师特征，不证明从自然低分位发现目标；[HQA](https://github.com/luqie0106/multimodal-object-detection/blob/fb8403980ce6e9c300ab23ecf816607cefef6a9b/docs/MMD_detector_round7_results_20261220.md) 原本只重分配有 .50 几何的 slot，实际改动 0；[直接局部分类 5efa0503](https://github.com/luqie0106/multimodal-object-detection/blob/5efa0503f2e2848aa3d704bc923fda50566a8293/research/codex_new_boxes_1222/REGIONS.md) 已分正类/背景压制/发布，这里只作成熟双池共漏交集回读及独立 OOF 源局部一致性计数，不再次解释原日全域坐标实验。
