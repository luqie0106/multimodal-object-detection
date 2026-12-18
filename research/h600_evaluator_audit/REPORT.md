# H600 → 线上：评分口径轻审计（2026-12-18）

**结论：没有查到课程线上评分器与 E05 存在已证实的实质口径差异。** 公开规则的主干一致，服务器实现未取得，不能声明逐行完全同口径。近期低幅度结果先排查「不是同一预测链、不是同一数据域」，不要为了贴榜重写阈值。

| 口径 | 原课程 PDF 第 3–7 页 | 已核本地 E05 | 是否有证据说明服务器不同 |
|---|---|---|---|
| 类别与输入 | 连续 ID 0–11；GT 五列，预测六列；归一化 cxcywh 和置信度 [0,1] | 12 类相同；预测 cxcywh 四值 [0,1]、宽高正；转角点后用连续面积不加像素 1 | 没有。角点越界究竟裁剪/拒绝/保留，服务器精度与零边界未写；E05 可接受四值合法但角超图的框 |
| 匹配与 AP | 逐类置信度降序，在本图匹配未占用 GT；IoU≥阈值；.50 至 .95 步 .05；101 点正文明确 R>r；类/阈值等权 | 同主干；多个候选 GT 取可用 IoU 最高，等 IoU 保留 GT 行顺序；R>r 求精度包络算术平均，无包络取 0 | 没有服务代码。等分、等 IoU、多 GT 顺序、空包络细节未知；不能擅自改成标准 COCO 的边界解释 |
| 每图 100 | 按置信度截到 100、同名 TXT、无框为空文件；无任何每类别 quota | 过合法性过滤后跨类 stable top100；纯评分函数可用缺键表示无预测，提交验证器另需完整 1000 文件 | 实际服务 tie 和先判非法还是先截断未公开；成熟生产 ZIP 已满足 ≤100；NMS70/.001 不是 PDF 的服务器规则 |
| GT 细节 | 五列；无公开 crowd/ignore/重复/零 GT 类实现定义 | 原 GT 重复行保留，cxcywh 容差上限 1.01（曾实有一例高度过1）；不裁角；零 GT 类 AP=0 仍除12。空预测降召回不等于空 GT 类 | 未知。不要推导「服务器去重/忽略某类」 |
| 数值与榜 | PDF 没定义四舍五入/截断/排名 tie 或公开/私榜子集 | E05 內部 float；正式 TXT 通常保留 8 位，稳定同分沿预测/图像顺序。榜面只读到有限位数 | 不能由同显分猜隐藏成绩、rank tie、标签集权重或服务器解析顺序。PDF 页7把文件名印成 resuls.zip，实际平台接受的 results.zip 以已验实物与用户平台为准，不是评分差别 |

## 本地已知差异，不能写成线上差异

- [E05 源码](https://github.com/luqie0106/multimodal-object-detection/blob/1485a1e40f54bd7ba6f1ec024cc3a70f519bbf17/e05_competition_eval.py#L39-L124) 与 [早期本地回执](https://github.com/luqie0106/multimodal-object-detection/blob/1485a1e40f54bd7ba6f1ec024cc3a70f519bbf17/docs/E05_competition_review_codex.md)。相同 H600 候选的 E04−E03 在 E05 规则仿真为 +0.6022 pp，在 Ultralytics native 为 −0.0054 pp。native 先用几何匹配、再按分排 AP，梯形积分，分母只含有 GT 的类，排序代码也不同。后续成熟 fast scorer 以逐臂逐类×阈值做 120 格 E05 逐项核等；这是本地算法对照，不是服务器。
- [W-LT 实验归档](https://github.com/luqie0106/multimodal-object-detection/blob/19013cfa55387b65a02e4afc04aad1615dcb2256/research/vote_geometry/RESULT.md) 是 25 槽/38.5、42.5 票、H600 600 图 4028 GT、只有 S0，两个池共用同一批图；[RealHS 锚点验证](https://github.com/luqie0106/multimodal-object-detection/blob/62e8bd9/research/sam27_realhs/RESULT.md) 是真实 26 槽/46.5 票；使用 RF/C4 Full、R34 等生产资产、原 RealCredit、NMS90、SAM33、Agree20、HS 和最终 Top100。真实 #149 回执另验 1000图/100,000框/12类。这不是只把同一份输出换了打分器。Full 模型见过 Train2000 中的 H600 则不能把 H600 分当该模型的独立泛化检验。
- PDF 第 4 页引用的 [公开 MMD_baseline 测试脚本](https://github.com/Hongyao-Chen/MMD_baseline/blob/main/test_yolo.py) 为 YOLO 推理并打包日志，不是 Paddle 服务器评分实现；官方 baseline 本地 .25 也不是服务器要求。不同 AIC 暑赛的资料不是本课规则。

## 最小保守处置

Mac 上实跑既有 E05 11 项单测全过，另只用合成框生成 conformance-local.json：同分先TP/先FP可把单类 toy AP 改为 100/101 或 50/101，跨图 tie 同样依赖输入顺序；每图第100名并列可决定另一类别是否有席位。本地接受四值合法但角越界。只改变 R> 与 R≥ 时，完美单类 AP 为100/101与1；因是同一单调精度包络，固定匹配下端点写法至多改变每格1/101。这些是可测的边界，不代表真生产存在足够 ties、也不证明它解释近期差异。

不要求任何新 GPU 或全量重放，也不拿合成包提交。若负责人后续需核 server，首选向课程方拿脚本或官方给的带预期 AP 合成用例（0.5 精确阈值、R=.5/1、同分顺序、100/101、缺类/ignore/裁角），否则保持 E05 版本。先使用**已经缓存合法的同一候选**，标注 H600/B700、REF endpoint、是否有Full曝光、S0或Full RealHS；比较同域同阶段后仍反转才讨论迁移风险。排行榜只记已展示分及对应包 SHA，不把同显分算真零，不立新阻断门。未运行真实评分。生产只读取回执和源码，未读取任何 Test1000 图像、GT 或预测候选。
