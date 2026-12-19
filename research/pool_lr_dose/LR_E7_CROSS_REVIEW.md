# Swin-L L-R 冷入口独立准入交叉审查

被审提交 270a34efd9e9b1974d24172eeb9626a1647c087c。结论：**不直接当正式 release，修复已证绑定错误并补真实预算/持久接续收据前不能启动。** 无新 GPU、训练、H600 预测/标签或队列写入。

1. **真阻塞且可最小修复。** coordinate.py 的 Hungarian tap 必需参数写成 pred、gt。实际训练用的 v5-fused-msda 固定 vendored DETRHead 调用恰为 pred_instances=…、gt_instances=…、img_meta=…（detr_head.py:426–429）。CoDINOHead→DINOHead→DeformableDETRHead→DETRHead 未覆写这一路。独立 CPU 小夹具以该真实关键字调用，原匹配签名成功，打开 cold tap 则 TypeError assign() missing 2 required positional arguments: 'pred' and 'gt'，关闭 tap 恢复同结果。应对齐签名、透明转发原参数，补 CPU 回归，不改算法，不需要GPU找已知错误。原静态3项均通过，未覆盖此调用。
2. **已有真恢复证明。** 独立只读取原 E7 正式终态：ca266bd8e2ecabac1f527ab7ab0263ac40c1f0b4429a7cf480aed3a49fd99590，475,925,445B，update4900，next_epoch8，next_microbatch0，真释放，356 Adam 槽。cold E7 receipt 另有逐张量 moments identity。21个重置张量中19个分类/DN高组（主类14，ATSS2，RoI类2，DN1），RoI回归2留低组。无重启 Adam；首步2e−6/5e−7低于原4.984e−6，5199与5200在峰1e−4/2.5e−5，5599降到9.87468e−5/2.46867e−5。是重设 LR 的续训而非原轨；不存在新的“组间同等剂量”因果对照。
3. **FP32范围明确。** 只在本实例 outer query main/aux0/aux1 的回归残差加 reference 与 sigmoid 转 FP32；原 BF16 特征/回归 MLP、内层 decoder、完整训练目标不变，沿用 fit.safe_loss 关闭原 matcher/L1/GIoU AMP。去噪与分类保留原入口。原 CPU 只证明2/4维参考与梯度链，不能冒充整模型三路 backward；第一真实更新需分别见证 native fused 路径和 FP32，前20实际optimizer step、有效参数更新、显存及剩余吞吐计费，不新增GPU夹具。B共享/原低LR没有编辑。
4. **正式生产编排尚缺。** fit_once、export_pair、CPU publisher、score_pair 均为需原 R4/R5 已签 T/tool 注入的冷函数；已有原证不等于本次独立 systemd 入队。总45 GPU分钟必须由真实锁时钟跨阶段扣减、训练子时限单独硬绑定（当前 cold validate 实际用 ctx.due；需 T 证明是训练子 deadline，不仅为总时限）。36+7+6的子阶段硬顶相加49，不默认双导出已覆盖。先确保 E8封存，只有剩余覆盖另一完整前缀才允许E7；否则同精度因果比较未完成，不用旧E6 FULL替代。两端点须独立严签同H600 600图、同 stock Top300/SoftNMS .80/FP32 outer，真GPU释放之后 CPU 标签评分；强池 C3×4/B×2 保持，不视为新增生产。
5. **只支持此次完整 E8 边界。** R-native compact checkpoint / CPU独立全体 .ckpt/.pth方案可用，但入口和 schema 硬绑5600、第8轮，未证明任意轮发标志、停在下一完整界、重新开之后 RNG/sampler/moments 跨任意轮连续；首轮异常就保存原E7，不能自动重训或开E9。完整文件与可独立续不应在实际发布/复读前声称已经具备。所有确认项不打断任何原任务或改共享调度。

复核资源：Mac 仅短源码和 CPU fixtures；天选只读指定 E7 小JSON和 v5 vendored 行，未加载权重、无正式 AP。已即时向实现人和根报告阻塞。
