# ECDet-X A700 稠密定位监督：冻结执行记录

仅执行已批准的 [67e6ee7 §B](https://github.com/luqie0106/multimodal-object-detection/blob/67e6ee7e9d257b2183d804414cc1263b84d02a82/research/ap_preservation/PROTOCOL.md#b-训练备选改变进入查询选择之前的监督) 和 [5561d67 独立审查](ENCODER_REVIEW.md)。静态入门 [e117091](https://github.com/luqie0106/multimodal-object-detection/blob/e11709146f6186cf6195ec4e2498fc3df1fdeacc/research/ap_preservation/A700_STATIC_RESULT.md) 已完成，不重复。未进行实机 GPU 准入，未读取 H600、Test1000，未生成生产资产。只有一次真实 20 步／至多 17,500 步，不重复母对照、不动 main。

## 母对照与无 H600 边界

- source_inputs.json 直接从天选旧 F_A 实际入口、配置、旧回执、切分及底层 BaseSolver 生成哈希。母体是 C-3R A700 formal/train_formal.py 与官方 be9c77cd…，真训练 seed 46，不是切分 20261217。350×50、1024² b2、2 workers、shuffle、drop_last，BF16/FP32、裁剪 .1、原 6 AdamW 分组、原始 warmup 2000、flat 24、停强增强 48、17500 optimizer = 17500 EMA 调用，含一次零 LR。历史没有逐轮 H 评价，但构造过 H loader/evaluator，末轮按旧出口导出 H；新臂不重作或依赖此工程阶段。
- 在对象创建前移除原 val 与 evaluator，保留 native 训练对象构建顺序；仅比对旧终点元数据，不载入 F_A 权重。实机比对原主路、EMA 全量起始指纹 fba4f7ac…、加载/重置/缓冲列表和优化器组。按同一 A.json、A 清单和实际排序的 CocoDetection IDs 建 loader。若起始或配方语义不匹配，停止，不追加训练。末轮另构造 B700 loader，首次读取 B 标签文件仅在正式训练完成之后。
- 辅助头独立 CPU RNG 域（seed 固定 46）构建，不推进主路 RNG；接 HybridEncoder 的三个原输出给共享 256→64 的 1×1、3×3、GN8、SiLU、1×1 五通道。头卷积使用 BF16 autocast，FP32 focal + 逐对 GIoU，仅正点回归，按批正点数归一乘 .5。标签使用随机增强后有效 cxcywh，中心网格闭区间、每轴距中心 ≤1.5s、长边分层、较小面积优先、原序平局。无有效正点的 GT 仍由原路处理。辅助组并入原两个 LR=.0005 组，权重原 WD=.000125、norm/bias 0。原训练 loop 合并裁剪、原 EMA，评估剥离 dense_aux 且加载严格校验。不启用标签泄漏式损失、M 分支对照或迁移。
- 第一次非零 LR 更新、一次零 LR、前 20 实际采样、薄框正点分层、辅助与主路在编码器输出处各自未裁剪梯度与辅助传到编码器权重，以及主路、辅助权重变化均写准入回执。第 4–20 步稳态实测、20%安全余量、存档耗时、预留评分成本，超任一硬限即停。保留每轮原生日志、最后完整轮界和原生 EMA。不得从中间轮选权重；轮界检查点保留，但不自动重跑新尝试。
- 真实 700 图导出一遍 BF16 原生 Top300；坐标、类和原生查询门用 R19/官方 PostProcessor 并验证 logits sigmoid Top300 一致。CPU 复用原 R20 .001、同类 NMS70、2/4/4 WBF .75、Top100、E05 与原 B700 R20 组折及 600 次场景配对。核对旧 W0 配对数组和原单流点值。固定 F→F′ 单槽等权替换；不拟合、不去 F、不读取 H，不运行集合 M。逐档独占、原 W0 已兑现、净救回和损伤、WBF 新生及 Top100/贪心流失与边界报告分别归档。冻结所有 AP 门，不以辅助代理改善代替 AP。B700 不是独立确认；未过门保持 STOP，全部过门也不自动训练 Train1400 或生产。

## 执行及预算

串行现有 FIFO 尾部，无优先级抢占；旧 RF Full 只按各自门推进，RF 投资阴性本身不取消本任务。外层 FIFO 不占 GPU 锁，天选 mmd-ecdet-dense-a700-20261216a.service 启动原生 F_A 冻结 entry 由其亲自加锁，保证锁在 exporter 后释放。训练/前向及导出各硬停至多 160/5 分钟，总服务 <=205m，CPU累计 <=300 核分、主存 10 GiB、reserved 6.6 GiB、盘 8 GiB、无 swap。训练沿原 2 数值线程与 2 数据 workers，评分绑单核单线程。服务预算含控制开销、失败、真实前20步。不会尝试第二次。Mac 合成格点单测通过；不把这当实机通过。核收看 child service 的真实终点与 20-step-admission/result/assets，FIFO wrapper 退出并不等于科学通过或完整结项。
