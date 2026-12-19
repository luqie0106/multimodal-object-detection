# Co-Deformable B：辅助查询注入 CPU 准备

**状态：已跑通 Mac 原生 CPU 工程接口，尚未在真实 B E10 权重或 H600 图像运行；零 GPU、零训练、零正式评价、未部署或入队。** 现有正式线上及 H600 成绩不变。

## 不是首个 RoI 注入

[Kiro R28 固定报告 §3](https://github.com/LouisLu010/multimodal-object-detection/blob/72177d1ec6f6f3b94d1ce37b7f9439b78f7be1d3/research/kiro/reports/20261219-round28-codetr-dose-multihead.md#3-辅助查询注入多头联合推理假设-i-1)提出补用训练期协同查询。追溯天选历史封存及本机 Codex 交接，旧版**已经执行** B E10 的 120 张 H600：RPN Top300、对应 RoI pooling、原生 forward_aux(head=0)。不是误用第5个 decoder 层：真实 forward_train_aux 本就 x[:-1]。原 Q32 **47.0270%**、RoI 原生 **45.5599%**、ATSS 原生 **46.9202%**，旧 RoI 注入 **5.5984%**，错位特征 **9.8565%**。这不是“少几个框”的阴性，不支持再做同配方。旧探针不使用 RoI 前景/背景筛选、不融合源与 decoder 的同类概率，未运行 ATSS 原生 anchor 对应注入。此方案只准备这些**尚未试验的区别**。若要节省算力，不再重试 RPN 旧路；ATSS 才是最清楚的新增入口。不据这份先验自行删拟定对照。

旧 B 600 图三头一次前向实际用 **156.92 GPU 秒**、reserved **1.20 GiB**、7,200 fused forward。旧 NPZ 有 logits、坐标与 RPN，不含五层 encoder 上下文，也没有 ATSS 原生预 NMS anchor 与 token 逐行映射。不能从旧 final box 猜父 anchor、不能靠旧120图 RoI vector 重建全幅 cross-attention。若未来批准同图一次前向，两条注入、原生三个头和 Q32 都复用该次 backbone/encoder，不为每个对照重复提取。

## 真实架构合同

- B 是旧 **CoDeformDETRHead，300 主 queries、12 类、6 个 decoder 层**，不是新版 Co-DINO 的 900 queries。Upstream 固定 26653521e47157fdd819e764b4bb949057ea9f3b：co_detr.py 的 pos_coords 依次追加 RoI、ATSS，故 **RoI=0、ATSS=1**。训练 ATSS 用 level→y→x→anchor 原始 anchor 加对应 cell 通道；RoI 用回归前 proposal 与该行原生 7×7 pooling 空间均值，不在回归后坐标重裁、不用 FC logits 当空间特征。各原生头共享主 encoder 的四层及额外 downsample 第五层；aux decoder 只取原四层作为 cross-attention memory。
- 真输入为 1024² 等面积保宽高比 resize。查询坐标除以有效 W、H，不使用 padding 宽高或旧原图宽高。原图比例等价逐轴逆 scale 再归一化。B 原冻结 runner 实际无 padding（仍验证真实有效矩形与张量边界），不重裁、不翻转。合法原生 anchor 中心在有效图，原始 anchor 可越图边，保持训练入口语义；输出按原方式在有效图像范围裁角。
- ATSS 用原 native per-level score_thr/nms_pre 与 sigmoid(class)×sigmoid(centerness)，明确保留 level/y/x/anchor/flat 索引；一次固定类无关 NMS .70 以 native 回归后位置去重/取最多 300，**注入的位置仍是原始 anchor**。新 RoI 用同一 RPN 行的原生 RoI 预测，前景最高类概率应超过背景，score floor .001、同一类无关 NMS .70 与 Top300。RoI feature 绑定未回归的 RPN 行，不按排序或空间近邻移接。
- 两个各自的 forward_aux 独立运行，不混入 Q32 自注意力序列。单图没有查询填充，query self mask=None；图像有效区 mask、特征层 valid ratio 由真实原生 head 生成。七元接口仅用坐标 [1,K,4]、特征 [1,K,256]，五个其余位置均空；不调用 get_aux_targets 或 forward_train_aux，不喂 GT。沿原轨迹执行 decoder，仅末层复用 Q32 FP32 支持。输出类别/分数取固定 max over c of sqrt(sigmoid(aux_logit_c) × source_prob_c)，两路同类；不扫描概率校准或阈值。
- 每个原始 J 候选单独封存查询号、原先候选行、真 anchor、原生回归 seed、原尺寸/有效坐标、逐类源分数和输出 logits、确切池化特征与分支来源，外加原生 Q、Q32 raw300/query/class/并列顺序、原 ATSS/RoI。每帧无覆盖、原子 SHA 封存。首32 的原生与 Q32 对既有真实 GPU 原件做严格核对；不接受按排名模糊对齐。

## 可执行入口与复核边界

1. [verify_cpu.py](verify_cpu.py) 已在 Mac 实测钉住旧官方父本 507,000,751 B 和原 Co-Deformable 架构（按旧 transfer builder 构造12类），用人工五层 map 和矩形 padding 运行。**真实模型接口，不是 B E10 真图，不重提特征。** 原 Q/Q32/ATSS/RoI 各 100，Q32 raw300 300，J-ATSS 103、J-RoI 159；实际 CPU MSDA **24 次**（encoder6、主6、两个 aux 各6），**6.32 核秒**，无 GPU/训练/正式 AP。[回执](ENGINEERING_CPU.json)。
2. [future_infer.py](future_infer.py) 是待批准的唯一完整入口：实源、原 B E10 检查点、H600 images-only 清单、原 fused MSDA 各钉身份。将来外部 user/sole operator 要独立签发许可 SHA，再经原 systemd 共享锁和真实 cgroup；目前**无 permit、无登记、无获批的 GPU 分钟**。首32同次前向现成输出计费、直接纳入全量；身份不符或实际外推超限即停。采用原旧 raw/numerical 合同，不重跑旧原生对照。期望 fused 次数按两条有支持的支路计数，最低无 CPU fallback。不会自动恢复、打开 GT、训练、生成生产包。
3. [pool_contract.py](pool_contract.py) 与 [evaluate_pools.py](evaluate_pools.py) 准备以既有 E05/RealCredit/TransferExpanded 在同一旧 B Q32+L 池比较 REF 与三条单档支路：
   - **SLOT**：Q32 与两路 J 先原规则 NMS70 再竞争同一 B 槽，原 B ×2 保持；
   - **BYPASS**：J 跳过 WBF，**无来源票**，按既有 side 语义以 2/原总权重缩放一次，再用同一冻结 32 维 RealCredit；没有伪填 source 特征；
   - **ADD**：原池保持，两个 J 先去重合为一条独立 ×2 流，不能拆成两票。同一冻结规则，不扫参。
   三臂保留其它路、固定 side routes、NMS90/Top100 与实际官方 AP。统计候选及增强事件经 WBF→信用排序→NMS90→Top100 的真实保留，报告 .50/.75/.90/.95 新增、损伤、已覆盖实例定位改善与正式匹配兑现。完全相同的来源行有歧义时记录共享 lineage，不冒称唯一归因。GT 只在离线归因，不反过来选候选或改配置。两项工程夹具通过（先验证原路径与3条票/旁路、封存不可覆盖），尚未跑真实成熟双池。
4. 主交付是实际 native 三头、Q32、J-ATSS/J-RoI/单流 U 的正式 mAP50–95，与 P2E2/P13E2 的 SLOT/BYPASS/ADD。没有旧 STOP 改判、对照赢家反选或正式生产。

### 预算是估算，不申请当前新增资源

以旧实际157秒为底，完整单次提取估 **GPU 4–6分钟**；两个额外 decoder 不是两套骨干。没有新真吞吐。若另外获批并具备既有额度，建议硬边界 **≤8 GPU 分钟、显存 reserved 4 GiB、主存8 GiB、无 swap**，其中首32外推必须覆盖整链，失败停。600 图全财产 raw FP32 向量及正式行估增盘 **≤0.65 GiB**。成熟两池另为纯 CPU：旧6个 S0 实际8.59核分钟，此次还要完整原生校验、精确 WBF trace 与六阶段归因，建议后续审批 **CPU 25核分钟、墙35分钟、峰值主存5GiB、GPU0/无swap，单核单线程**。不得为省预算减少对照、改剂量、重提图、追加拟合、扫参或转生产。
