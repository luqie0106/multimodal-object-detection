# R27｜三族共同偏差的方向可识别吗？

2026-12-16 · Astra XHigh 独立科研设计 · **只送审，未运行**。这里的 R27 是 12 月中旬序列，不是主项目历史 R27。依据 `origin/main@f6289452a72cd1396afdca45afb356f7be72dc63` 的 AGENTS。仅核对已提交的报告、实现与回执，没有在天选开服务、读取预测、拟合或评分。

**建议只申请一次 B700 证伪。** 值得检验的不是又一个学权重的网络，而是：几路检测给出的同一条边全都偏向一边时，已有证据能否在新场景中预报“应往哪边越过所有候选”？如果收益完全可以通过把新框截回可见范围保留，就不把它归为突破共同偏差。先测方向，再验完整 AP，不做生产推荐。

举例：某一右边界的成员坐标为 99、100、101，独立请求给出 102；标签为 105。预测 102 可能只是选回了请求框。预测 103 才越过这组可用边；与同一输出截回 102 的正式 AP 差，才是额外这一步的可兑现效用。即使方向正确，其他边漂移、已准框受损或同类匹配变化仍可让 AP 下降。

## 哪些历史结果会否定一个过于宽泛的 R27

下表是已有实测，不是本轮读数。链接均指固定提交。

|已有证据|对本设计的约束|
|---|---|
|主仓 [R25 归因](https://github.com/luqie0106/multimodal-object-detection/blob/f6289452a72cd1396afdca45afb356f7be72dc63/docs/MMD_R25_cross_review.md) 的旧 R24-B 部署残差绝对值均值 .00230，需求 .08513，方向约 53%；[R26](https://github.com/luqie0106/multimodal-object-detection/blob/f6289452a72cd1396afdca45afb356f7be72dc63/docs/MMD_R26_execution_report.md) 分布离散度与绝对误差相关不等于方向可学。|不用合成误差、均值或绝对误差 AUC 代替方向；必报实际位移和越界量。|
|最接近的反证 [P-Q2](https://github.com/luqie0106/multimodal-object-detection/blob/f6289452a72cd1396afdca45afb356f7be72dc63/docs/evidence/ecdet-pq2-20261214/README.md)：ECDet 单模末层查询及边界特征相对摘要，带符号残差 ΔR² −.001571，V 半步 mAP −.0105 pp。|**不主张首次读出四边残差。** P-Q2 的目标是单模到 GT 的全部位移；这里先扣除跨族、提示及关联候选已覆盖的部分，区间内目标置零；对照才判断哪一部分产生实际收益。|
|[R20](https://github.com/luqie0106/multimodal-object-detection/blob/732a36961794595ace56872eedd7aa834d79a267/research/r20_lgf/RESULT.md) W1 +.12152、W2/W3/W4 −.65911/−.15120/−.42024 pp；O-hull +7.23363 只是对**簇内逐边区间**裁真值。[W3 归因](https://github.com/luqie0106/multimodal-object-detection/blob/29baa927b819120b4062971ae5450a7eee72eb07/research/r20_lgf/evidence/w3-coverage-ablation/README.md) .95 TP 377→393，而 AP95 −2.07821 pp。|既不把 Oracle 当可学空间，也不把微计数当 12 类 AP。保留 W1 参照、全类指标和高精度损伤约束，不按已知稀有类修补。|
|[R21](https://github.com/luqie0106/multimodal-object-detection/blob/c83ac6e18727b226daa7feab091a5cdd791ce46e/research/r21_fusion_design/RESULT.md) 精确 ΔAP 动作选择 −.04079 pp；[R23-A](https://github.com/luqie0106/multimodal-object-detection/blob/a6d9bb467ba2eb3fc93da286848188f0341877e4/research/r23_a/RESULT.md) R2 未胜置换；[R23-B](https://github.com/luqie0106/multimodal-object-detection/blob/f13d54b3b5fa623f018ea51d4c67899046e923f3/research/r23_b/RESULT.md) 原生不对称单斜率保宽平移不胜几何，未做 AP。|不选有限菜单，不再只沿一个固定方向平移；允许对边异向。训练折内整行置换，分开检验总体偏置和实例方向。|
|[R24-A](https://github.com/luqie0106/multimodal-object-detection/blob/15d06dcbac5987a565ca458df70e59d40fd696bc/research/r24_a/RESULT.md) 请求框直接走 1/4 步 −.43565 pp；[K1](https://github.com/luqie0106/multimodal-object-detection/blob/0ecce69aa406fd46f9c8831a08e1f2bd1d3be0e9/research/r24_b/RESULT.md) 三族 M 共模 95.03%，mAP10 留一 GEO 却有 +.321/+.196/+.526 pp。|前者不否定请求隐状态；后者含标注噪声、取决于分解。这里的“共同”只指同一匹配标签落在所列候选同侧，不估不可约误差。|
|[R25-A B0](https://github.com/luqie0106/multimodal-object-detection/blob/c49371e9ab1f6d59b7f77b8da6647a7974f4485f/research/r25_a/RESULT.md) h 令存在性 LL 相对降 3.56%；[B1](https://github.com/luqie0106/multimodal-object-detection/blob/310047581c6911d52f0bafc74fe21fa0d6ba8ee9/research/r25_a/B1_RESULT.md) 重排较 R22 +.35446 pp，去 h 对比区间跨零；[B1-T](https://github.com/luqie0106/multimodal-object-detection/blob/fcb74a77930b04f991522c6c1bc07583f2d3de21/research/r25_a/transfer/RESULT.md) −.02211 pp。|存在性与位置方向是不同任务；不改分、不用存在性做事后门控，更不假定强池可迁移。|
|[R25-B](https://github.com/luqie0106/multimodal-object-detection/blob/e7fb46572f3d0335305d24eda8da0fd090ec61fc/research/r25_b/RESULT.md) SET-F 对镜像 mAP10 +.02639 pp，DIST−SCALE +.00297 pp；次峰比与近端事件相关。|备用框抽样不是本轮问题。不能把 33 档当校准后验；扣掉低阶矩后再看剩余分布是否增量。|
|[R26-B](https://github.com/luqie0106/multimodal-object-detection/blob/4a7e6d9a5ef339da4d9d694f8a5cdadca4df108c/research/r26_b/R26B_CLOSEOUT.md) S3 .95 净修复 11,971 对，包络净 −.378023 pp；[DAI](https://github.com/luqie0106/multimodal-object-detection/blob/c9cc6baed4c25644a07bbfdfe028d4ac885e5d84/research/r26_a_dai/RESULT.md) k10 前 1% 承载 87.17% 权重，h 的关键位置增量未辨明。|不把改对次数或决策近似权重当效用。报风险分母、原排名和包络、配对区间；不根据损伤位置另训。|

## 独立裁决

**尚未在核对范围内找到同时满足“三族真实折外 + 区间外目标 + 同预测投影反事实 + 固定席位 AP”的重复实验。** 这支持有界证伪，不支持乐观收益预期。最可能的失败是内部表征只反映难度，或能辨符号却很少迈过最外侧候选。若只能改善区间内选择，就按外推机制未获支持结案，不把高阶分布、更大网络或 GPU 作为默认续项。

见 [唯一冻结协议及预算](PROTOCOL.md)。本次从头到尾没有新实验；即使开发门通过也需负责人另批独立确认。
