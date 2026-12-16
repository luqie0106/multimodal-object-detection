# R26-B S3｜新增资产及复用接口

[协议](PROTOCOL.md) §5，执行源码 `77e9e51e72244b151ecd60a4e379c69b279481f2`，继承 [S1/S2](RESULT.md) `834af0cc35fe0d0c6b90dcc12180c2f065734fe3`。见 [资产 SHA256](evidence/s3/outputs.sha256)、[资源](S3_RESOURCES.md)。输入文件和原版 V16 资产 SHA 由 [结果 JSON](evidence/s3/result.json) 固定，包括 C3 场景来源、既有 H1/H2 分数与汇总、B1-T 真实父框与锁定分数、B OOF 及 S2 约简预测、三族 H 原生见证。**未读取 Test1000、生产目录、完整权重；不评分额外 H 预测臂。** H1/H2 缓存的 monotone 列、B1-T 的 N/D/V-only 列未用于评分。H1/H2 分池计算，绝不按不同池的席序配对。

天选目录：`/home/luqie/projects/mmd/runs/research/r26-b-s3-20261216-1050a/`。其中 `ledger.npz`（SHA256 `3bac61ef13a43ef53b7b4183ebec3b9c2962b46ecc2696d6a38941af4cd7fbb8`）只留天选，给可能后续获批的核对留用。键为 H600/P13E2/原 stem/原席；offsets 不齐长，59,968 行。cls、fold、scene/sid、Z，以及 REF/M原排序、类别内排序、图类内排序、各档 GT 命中、包络和 AP 均可复用。原始 raw/c/u 是冻结输入，raw_v 与 raw_hit 只是已批准的消费和标签反事实，并非新生产分数，未对 raw 算 AP。match 的 GT ID 以图类原注释序为准。已有 H1/H2 逐笔分数未复制。

结果 JSON SHA256：`942a966455a22275484a0f397a5563c5d2554458042eb391d6e097c9800bc306`。关键字段：

- endpoints 是同场景 H1/H2 各自 W0 与 R22 的差、再逐次重数作差。主读数为 H2_minus_H1；所有区间为 95% 描述区间，未动冻结门。
- REF_to_M 与 [S1/S2 字段](NEW_ASSETS.md) 同义，pairs 只含 .95 的一行。对等全域秩时用原 seats 与稳定图序，抽样权重场景内一致。
- shift 含逐类全量 V/父框统计；grid 是 B 同类归一化面积中位点与同类 F.50 有支持的中位点，零支持另列。两域各自给配对/重数分布读数，不拼 B/H 区间，不拟合。无支持均值标 null；有限样本一侧无支持单独计质量。
- conditional 是 s_raw 和 c 各自固定十分位、全量同席平方损失归因。direction 为 (y−c)(u−c)，step_l2 为 (u−c)²，equal_saved 为原平方误差减等权平方误差。此处不开关旧信用，不重排新策略。
- witness cross 矩阵行是 V remaining 未变/变，列是 Y 未变/变；cross_by_T 列换成该阈值的匹配身份未变/变。cols 按 F/R/D 各 .50/.75/.90/.95。剩余绝对量分位按 0/1/10/25/50/75/90/99/100%；max 信号完全不因顺序变化。原始同图同类全部竞争席保留，不读取 RC 前被筛掉的行。
