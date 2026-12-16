# 首批新增资产｜仅 B700

[冻结输入](ASSETS.md) · [原协议](PROTOCOL.md) · [实现](ledger.py) · [服务入口](stage.sh) · [资源](RESOURCES.md)。所有原始行、GT 匹配与拟合预测只留天选。聚合结果 JSON 由天选、Mac 双端 SHA256 核对。

根目录：/home/luqie/projects/mmd/runs/research/

|子目录|文件|SHA256|
|---|---|---|
|r26-b-s1-20261216-1039c|ledger.npz|f9efb5c43b19294fedeb732d8f9430e61bd81c682f78def2a2a4351f6f0609bc|
|同上|[result.json](evidence/s1/result.json)|cc9664e7c1baaff4d2b310abd7bc9a680ae1e824671ecba1b79784b5251355a0|
|r26-b-s2-20261216-1040a|locked.npz|d7e8540629efccb0f2ddc06d92d38c9004b8130252f22f58a1362c7659a18058|
|同上|ledger.npz|cc297fcd08d7ff491c1f9734d7f103615f1e3b7a90d4a879da907dc8b7a0e878|
|同上|[result.json](evidence/s2/result.json)|32273a7147e9120e6d99d54d10cbf8bfb6b1c7720caf50035e376c1eb074bb65|

**读取约定**。S1 W0/M/N/D/R 分别为原序、分解+h、去 h、直接 Y+h、原 R22；S2 m/n/d/v 分别为约简 M/N/D/R，P 为仅此一次的完整 M 与 R22 等权信用桥。locked 保存约简五头的场景留折预测和全部新增分数，不是可部署的全 B 模型。附带原始 fold、stems、列名。fit 顺序 pT/pTh/Q/direct/witness，各条为训练行数、留出行数、实际轮数、核秒。E=1 的 Q 训练行单列，推理全行。

- ledger 以 B/W0/stems[flat//100]/parent[flat] 为键，原席零基。另存 cls/fold/sid/scene/Z。各臂 s、rank、local 是原精度得分、全域类内零基名次、图内类内零基名次，平局沿 flat 原序。hit[t,flat] 为图类内 GT 原序号，−1 为 FP。ap[class,draw,t] 中 draw 是全样本、600 次 seed 20261207 场景重数、五折、290 个逐场景删除。env[class,t,j,:] 为包络值、最早实现该值的第 k 个 TP（一基）、flat（空 −1）、其一基名次、前置 FP、是否多锚并列。j=0…100。
- JSON 的 AP 与差按 metrics 顺序，绝对百分比 / pp。compare 由旧到新，差为新减旧；反向分解仍报相同总方向。class_pp 为逐类十档均差除以 12。delta.ci95 描述性，唯一推断区间为 S2.L.ci975。events.events 每档依次 GT 得/失、同 GT 换领、同 TP 改配、TP 激活/失活。Y_old/Y_new 取该对端点；Y_MSE 固定用原 W0 目标。损失名中的 minus 按字面方向，sum 为分子。分位顺序 0/1/10/25/50/75/90/99/100%。
- pairs.counts 每档 C、D、O₋、O₊、稳定 FP 同身份反转、稳定 TP 同身份反转、涉及 TP 位改变行的反转；rates 为 C/O₋、D/O₊。same/cross 及 ordered_subgroups 取前四项。ordered_subgroups 维度为阈值、分组、旧序前行组、旧序后行组、读数。分组依次为原 W0 每图前十、无 F、任一 remaining<max，0 否 1 是；跨组只计一次。分母为零不估率。tie_reversals 为解平/打平两行，各列 C、D、同身份、涉及重配。paired95 仅 R→M 的 .95。
- envelope.cells 逐档升/降/平/换锚格数，class_sum 是正、负、净格差原和；pp 为每档等权类及格后的百分点；transitions 为每组逐档 4×3×3，首维依次格数、正和、负和、净和，再按旧锚组→新锚组，空锚=2。crossing 只统计 R→M 的 .95 稳定 TP/FP 端点反转，十分位左闭右开、末格含 1，不是 AP 曲线。
- 启动失败保留 r26-b-s1-20261216-1037a、r26-b-s1-20261216-1038b 两个独立目录。二者未产生科研输出。成功目录还保留日志及启动、退出、资源文件。不要用本索引复跑未批准阶段。
