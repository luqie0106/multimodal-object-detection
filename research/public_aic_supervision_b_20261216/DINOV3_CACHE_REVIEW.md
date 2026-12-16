# DINOv3 缓存式蒸馏复核｜后备，不申请计算

## 1. F₀ 已有哪一份信号

- **项目可核实的模型身份**：[C-3R F₀ 训练回执](https://github.com/luqie0106/multimodal-object-detection/blob/f6289452a72cd1396afdca45afb356f7be72dc63/docs/evidence/c3r-20261214/fa/receipt-compact.json#L4-L40)、[1024 训练配置](https://github.com/luqie0106/multimodal-object-detection/blob/f6289452a72cd1396afdca45afb356f7be72dc63/docs/evidence/c3r-20261214/cfg/ecdet/ecdet_x_tx_1024_mmd.yml)：EdgeCrafter 源 d8752b75、ECDet-X／ECViT-S+，由官方 `ecdet_x_o3652coco.pth`（SHA256 `be9c77cd4def8aadd0cc679944ba57412f363de2d44f7c6b900289e61316314c`）加载，非分类/DN 头参数覆盖 100%，从项目 A700 监督训练到 F₀。不是随机骨干，不是另外加载裸 DINO；配置显式 skip_load_backbone。
- **上游可核实的训练谱系**：[原文 Table 1 / §3.3](https://arxiv.org/html/2603.18739v1#S3)及 [Appendix A.1](https://arxiv.org/html/2603.18739v1#A1)：公开设计给 ECDet-X 的 ECViT-S+ 使用 **ECTeacher-B**，是 DINOv3-B 先在 COCO 上作为 ECDet-X 骨干用检测任务适配所得。ECViT 最后一个 block 的 patch token 经单线性投影，用平方 L2 同时对齐 ECTeacher-B 的最后两个 block，蒸馏在 ImageNet-1K+COCO 训练图、224×224 单裁片强增强上做，然后才进行 detector 下游训练。这是官方模型谱系，可以作为 F₀ 继承该先验的证据；公开材料未给出 F₀ 上游 teacher 的训练快照 SHA 和全部中间记录，不能说核实了教师字节级身份。
- **两个容易混淆的结论**：官方通用 DINOv3-B/16 与 ECTeacher-B 不是同一检查点，前者未 COCO 检测适配；Air 则用通用 L/16，规模更大也不保证更好。ECViT 已在 token 粒度被蒸馏，不应把“用空间特征”宣传成完全新信息。Air 的相同位置 token 余弦可能有用，但其通道 Gram 对固定特征的空间重排不变；[原图 + 通道 Gram 实现](https://github.com/Air-0000/AIC2026-multimodal-detection/blob/984c1bd7106d749510f6d839d0b29c87dd31ca69/vendor/DEIMv2/engine/backbone/dinov3_teacher.py#L117-L196)及 B 组上界分析不支持它能辨认边界。官方 ECViT-T+ 的教师设计消融：裸 B 53.5，检测适配 B 54.3，检测适配 L 52.6（COCO）；不能把顺序直接外推到本地 B700。也没有任何 IR/Depth 新像素被 RGB 教师直接提供。

## 2. 唯一能辨认是否新增信息的反证设计

备选命题限定为：**在相同的项目 A700 RGB 图像与相同监督容量下，通用 DINOv3-B 对真正配准的局部 patch 相似关系，能否提供 F₀ 自身不能给出的、可兑现到 B700 正式 AP 的额外信号**。差异是官方训练图像上的本域逐图局部响应、训练端 student after-HybridEncoder 作用点和空间关系，不是“首次用 DINO”。此处只作可行性定义，不是正式冻结/获准实验。

同一 32×32 网格，只取合法格点向右/向下相邻两边。对教师或学生，单位化后取邻接余弦，得到两个标量场；不同通道数直接可比，不加投影头。待核坐标合同后，学生取原 HybridEncoder P4，按对齐像素固定 2×2 pooling 至 32×32；冻结 F₀ 自教师取原项目最后骨干 token 算同类型目标，若 tokenizer/adapter 的实际网格不支持严格配准则停止。DINO 主教师取 B/16 最后一个官方归一化 patch 输出，不含特殊 token。每一训练臂均用同样的 700 步、同一 A700 和原弱变换，原损失、相同学生层和可训参数，额外项只固定使用同一有效边归一化、同一损失与相同系数；系数/门严格另案事前冻结，绝不根据 B700 选。最低三组：

|训练目标|回答的问题|
|---|---|
|DINO 同图同位局部关系|待验证的新增空间监督|
|冻结 F₀ 同图同位局部关系|同容量、同关系特征的自教师；区分新增知识与普通特征正则|
|同份 DINO 缓存、图内固定位置置乱、保留各方向分布与有效掩码|同取值同容量、破坏空间对应；排除老师整体统计或同图捷径|

原 C（无附加项）可直接复用，不重训。如果主臂只胜 C，不胜同位 F₀ 或置换，就**不支持独立监督，停止**。若只让训练侧代理或单模变好、固定 2:4:4 E05 正式 AP 与场景区间未过门，同样停止。只有同时胜自教师和置换才可认为值得另议确认；不能因此把差异归因于单独一个来自预训练的因素，也不能在反复使用的 B700 上声称独立确认。更大教师、其它层、目标维度和损失系数不作为失败兜底。当前证据不足以优先于已有计划，不部署、不申请 GPU。

## 3. 缓存合同及成本

- **许可分开**：[Meta DINOv3 License](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/LICENSE.md)、[官方模型卡](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m)和赛事实际允许的 pretrained-weight / 本场图像范围均须核验。外部权重可以考虑，不等于有权分发、加载 LVD 图像，或自动允许第三方 checkpoint。只考虑 Meta 官方版本，不使用 Air 权重、其他队伍输出或外部数据集；A700 RGB 是唯一做缓存的图像。审批前未下载权重、未接受代办许可、未读 A/H/Test 图像。若官方许可、赛事口径或 checkpoint SHA 不能固定，停止，不从无来源镜像取权重。
- **同图同像素**：用实际训练 Resize/横翻记录，按固定 1024→512 的 resize（锁实现、像素映射、抗锯齿）从未归一化像素计算教师输入，再独立用官方统计量归一化。冻结 EXIF/取向、RGB 通道顺序、半像素中心及有效区域。两个水平翻转视图**分别**跑 teacher，不能翻转已缓存张量代替；按 A700 manifest 图像身份、SHA、实际增强像素/坐标变换哈希、teacher 源/权重 SHA 与精度、patch grid/有效边版本联合查找。B700 只做学生已冻结预测的评估，不缓存其教师输出。不支持随机裁剪、混样、强尺度；若实际尾训存在新增变化，按缓存 miss 停止，不静默插值或在训练时切在线教师。
- **不要囤整块 dense tokens**：512² / patch16 投出 32² tokens；B/16 的 768 维 FP16 cache 两个视图合计 2.051 GiB。若最终唯一目标为上表的两个邻接余弦，直接保存 [32×31]+[31×32] 的 FP16 标量和有效边，共约 5.30 MiB/教师（700×2视图），两教师约 10.6 MiB、另计索引与掩码。用 FP32 计算单位化/相似度再封存，许可证与身份哈希仍适用；缓存不进入 Git、不保存外部预训练数据/teacher activation 整图。训练时先释放教师 CUDA，再加载学生。官方 B/16 约 86M 参数（FP32 裸参数约 344 MB），实机 reserved 未量；不照搬 Air 的 21 GiB 运行配置。
- **估计，不是硬预算/授权**：单独串行预提取 DINO-B：1,400×0.20 秒×1.2≈5.6 GPU 分钟（吞吐为假设）；F₀ 自教师：按原 C raw 导出的 48.458 秒/700 视图×2×1.2≈1.94 GPU 分钟（hook 路径的近似）。三条 700 步训练及各一次 B700 导出按 C ×3×1.2≈12.74 GPU 分钟，合约 **20.3 GPU 分钟**；为获批方案预留 22–25 GPU 分钟、CPU 28–34 核分钟、服务墙钟 28–34 分钟、RAM 8 GiB、reserved 5 GiB、盘 5 GiB（含 checkpoints、缓存和正向开销）。没有实测不承诺；前32增广视图与首20步必须计入预算并实测外推。与直接套 Air 单臂的成本不同，不能为了压缩计算删除同容量对照。

**判定：阶段性后备。** 仅有“再蒸馏 DINOv3”“更大教师”或通道 Gram 的方案属于先验/目标高度重叠，停止照搬；本域局部信号设计尚无成本收益证据，不替代现有 Dense、RF 或任何已批准短训，不加入队列。
