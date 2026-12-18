# B2 无训练同源 reserve：全 H600 双成熟池准备

**建议只申请原 B2 GUIDANCE 补齐 H229，再验证固定加流。** 本轮仅轻量只读候选身份核查；没有新前向、双池评分、排队、Test1000、成熟特征补导或生产。原 [B2 正式结果 e41c7e0](https://github.com/luqie0106/multimodal-object-detection/blob/e41c7e0f0082e1df9eb472baa12809b3923adf4a/research/hybrid_qf/STAGE_B2_RESULT.md) 中，GUIDANCE 相对同父 NATIVE 单模 +0.110710 pp（H371）；学习坐标及有用性均未超越无训练分支。

## 已查明的资产、身份与边界

- B2 封存 SHA256 42c813e597f86e528c8e65feacc4adc4c6bdf3b469cec8edeca7ee7996ad0c98 实核覆盖371图，NATIVE/GUIDANCE 各37,100行。GUIDANCE 是原 native + 真同源 reserve、用原 .001/NMS70/Top100 处理后完整列表；不另有一个 native fast dedup 实验，没有独立原始 reserve、目标 encoder memory 或 token/reference。不能把两个最终列表相减重建前端。
- Dense1400 ECDet RGB Final50 EMA SHA256 3bf95f4ecb9bbb246d15d86327c722045d16b6c7e49a269c677162f46303669c，固定 QF RGB1024/BF16 前向及原后处理。QF 600 图封存 SHA256 7d04d5ace72937646ef5ff43c8e89c787a544c17795c795a788204de56a35400 的第 0 条原生臂与 B2 重叠371图每一行顺序、类、框、分数完全相同，可用作全600原生控制；其余 QF 臂不等同 B2 reserve。补229图时同一次真实 Dense 前向须逐行精确通过该原生控制校验。
- 原 guide 实际使用 A700 F_A、R_A/RF0、D_A 的类、框和信心，不消费外源末层视觉 embedding。仍按每源 .001/NMS70/Top100、ERD 2:4:4 WBF75 前64及轮转原始框去重前64。F_A 和 RF0 Stage2 完整 raw H600 已逐 SHA 审核；按原入口对重叠371图分别全部37,100入 guide 行比对，两者均 **371/371 完全相同**、类/框/分数/行序零差。可直接补 E/R 的229，无三族特征补导。
- Stage2 D_A 虽同 checkpoint，却不能作为 exact guide。三张只读 witness 每图都0/100逐行完全相同，类序差2/20/22，最大分数差0.001771。保留原 NRF D_A H371，按原 NRF FP32 D_A 入口只补真实229图候选几何，以少量原 H371 作为身份复现准入；不将同 checkpoint 的其他推理或成熟异亲本混用，不持久化任何源 query/embedding。
- 补229时按原 frozen B2，在排除原 native Top300 后的原生1200 reserve 中以原同类正 IoU 引导及原分补位，取最多96真实同源 token，原 masked memory token 与自身 encoder 回归＋anchor reference 成对。仍使用冻结 Dense decoder，预测类别/分数保持原生，绝不加载 B2 学习坐标或有用性头。这个目标 memory 必须真前向，不可由几何、末层三族 cache 或早期 QF 外部 query 近似。
- Dense1400 与 H600 训练图像 ID **0交集**，按原场景分组却是 **145张 Dense 未见场景、455张相同场景**。原 H371 对 A700 场景不相交，但包含全部145张 Dense 未见场景＋226张 Dense 同场景；新增229 **全部是 Dense 已见场景中的不同图像**。原 B2 残差训练243张与 H600 场景0交集，但本次根本不使用训练头。锁定全600，附报旧371、新229和 Dense 场景隔离145；这些是预定分层诊断，不调参、不拟合，不是新的独立迁移确认。

## 最小正式入口与实际成本

- 三臂 **REF / Dense native ×2 / Dense GUIDANCE ×2**。REF 保存原25路成熟锚点及验证过的全600精确回放证据，在新入口绑定真实资产与环境并抽查逐图候选坐标、分数与序号；若合同不同，不能冒用。另两臂都只加同一个 Dense1400 逻辑流，原 C3 ×4、IRX Real ×2、RF/XFinal、C4/Best 旁路与 R6/R7见证不变，不再给 reserve 单独票，不重新选择×2。各自总票40.5/44.5（REF38.5/42.5），C4/Best保留原分子并自然使用总票为分母。真实折外 RealCredit 32维、WBF75、TransferExpanded、NMS90、Top100 固定。先看 GUIDANCE−native 隔离 reserve 净值，再看两臂各自相对 REF。S0 不含 SAM/Agree20/HS，不能换算为 RealHS 线上收益。
- 函数入口 guidance_only.py 仅复用原 NRF D_A loader/gather（不保存 query）和原 B2 frozen_branches、prediction_rows、union；GPU 后再走已验收成熟双池 scorer。只验语法，**新入口未前向**，不得把准备视为准入。D 与 Dense 仍需隔离原环境，首批32计费；先核原 guide 身份及 NATIVE 分类别、坐标、分数、序号一致，再合并且断言恰600，封存后才做正式 AP。身份或资源不合格即停，不更换方案。
- **唯一申请：GPU6分钟、CPU14核分钟、服务墙25分钟、RAM6 GiB、CUDA reserved4 GiB、盘0.35 GiB、无swap。** 估计 GPU 锁2–4分钟、CPU7–10核分钟、墙10–17分钟，主存3–5 GiB、CUDA reserved约0.45–1.5 GiB，后者未实测。参考旧 TX NRF D H371 export 101.62秒（229约62.7秒）、旧 B2 导出300到350用8.98秒（229约41.1秒，不训）、原 B2 CUDA峰0.441 GiB及全服务RAM4.28 GiB；旧 H2 ×2四路成熟池重放352.35核秒，估算此 CPU 尾段。原高优先任务不动，需审批后才能真执行。
- **全600不是零GPU方案**。若以后只要 H371，可从现成 NATIVE/GUIDANCE 做双池子集评分，估计零GPU、CPU4–6核分钟；不代表全H600，当前不另申请。实际只读五类检查合计8.040 CPU核秒、4.214墙秒，峰约696 MiB，无GPU、无AP。
