# S-PAIR｜执行交接合同，不是运行回执

配套 [准入、配对和裁决](SEED_PROTOCOL.md)。这里只核对已有归档、实际生产者和评分器源码；未查询运行中的四臂预测或打开标签文件，未实现或启动服务。**待阶段一正式核收、确认独立任务和预算后**，先把四臂终点绑定到新清单，再冻结执行实现。核收失败、候选缺失或身份错即停，不能用训练中的文件、同名旧产物或别的 checkpoint 顶替。

## 输入清单与只读预检

下列命令是下游执行者的**只读核对**，不触发训练或评分。所有读盘和失败消耗计入新任务；旧目录一律只读。天选原评分解释器为 `runs/ops/r45-production-20261207/prodenv/bin/python -Bu`。入口 cwd 必须为项目根；独立输出另建目录，不回写四臂。

```bash
cd "$HOME/projects/mmd" || exit 1
r=runs/research; d="$r/r26-a-cfmrc-20261216"
grep -Fx 'exit 0' "$d/stage1-1797392089591055228.start.exit" || exit 1
sha256sum "$r/c3r-20261214a/"{split,B}.json "$d/"{H1.json,score.py,arm.py,result.json,ref-aps.npy} \
  "$r/r19-lf-e0-20261215a/inputs/B.json" "$r/r20-lgf-20261215a/"{R,D}/B.json.gz \
  "$d/"{real,rgb,real2,realA}-{done.json,score.json,aps.npz} "$d/"{real,rgb,real2}-native.json.gz
```

|相对 `runs/research/`，d 同上|期望 SHA256|
|---|---|
|c3r-20261214a/split.json|`d17a87e550f0bef689b9fba5b6e3b46882f6c820addfdc6b75f66f314036f2d3`|
|c3r-20261214a/B.json（标签）|`3a5e334c61ebf374c2dd00e3213503171b71564f71c5ac66ea538074ce12a34a`|
|d/H1.json（评价域及顺序）|`9356b0f71a32e1ca7a4efa22178e592050fd5755829d63d8f61859d3ee351e7e`|
|d/score.py|`5288e164bdcab83b4608a19e2d820a6598aee9ecac6deb274c46aa7f7bfb5ccd`|
|d/arm.py|`85f970af5acb9482ee42d66e77b5d9e90653078d3f7b99c3ca388544f88ac5a0`|
|F: r19-lf-e0-20261215a/inputs/B.json|`75abddeb667e48ec0f2065b59aae091b17f530c2e5cbe535092d7d3c433f0ddc`|
|R: r20-lgf-20261215a/R/B.json.gz|`a302bed6aabf1ddbc8f37e049430acd7bcfe398435ab6129f07fc2177f4c84c7`|
|D: r20-lgf-20261215a/D/B.json.gz|`51e15e9dd2259de5e5b1b3ad8bacc86d9e7fd43e44a0dd38436a89a252db9cb0`|

- [生产者](https://github.com/luqie0106/multimodal-object-detection/blob/1cc2b9597804afaf79e9d949ab7b6a62ae6e4ac7/research/r26_a_cfmrc/arm.py)以末轮分支 EMA 导出。逐份绑定 `*-done.json` 的 source、FA、arm、split、seed、init_hash、epoch、updates、checkpoint、sha 及 exports.native 的 path/sha/images/rows，与[阶段一启动回执](https://github.com/luqie0106/multimodal-object-detection/blob/1cc2b9597804afaf79e9d949ab7b6a62ae6e4ac7/research/r26_a_cfmrc/evidence/launch/stage1-1797392089591055228.start)（source=4e75960f1b0867c10fa5f147ef3182820d7f141a）、核收归档及上面文件的实测 SHA 对齐。四臂保全，只有 I/J/V 的 native 进入本次；不加载权重或 black。F_A 身份 `4d6a247891b5fdbb8d9916d27ef0c31b3bbe1e0b75b3602d25ef62cd5f495748`，不能拿导出文件 SHA 当权重 SHA。末臂退出且原 result.json 已裁决才绑定输出，**这里不预填尚未核收的 SHA**。
- 权威 GT 来自 [single.annotation('B')](https://github.com/luqie0106/multimodal-object-detection/blob/29baa927b819120b4062971ae5450a7eee72eb07/research/r20_lgf/single.py)，不是 R28/29 的衍生动作标签。按 images.id 连接 annotations.image_id；以唯一 stem 映射，保留标注顺序。左上像素 xywh → 中心归一化 `((x+w/2)/W,(y+h/2)/H,w/W,h/H)`，category_id 从 0 开始；GT 键为 (stem,图内原 GT 序号)，不是类内序号。B 全 700 图/290 场景/5296 GT，限 H₁ 后按 split.classes 顺序计数须为 `[950,39,604,168,165,97,274,8,226,48,69,0]`，总 2648。场景文件 `runs/val/mmd-r4a-scene-reviewed.json` SHA 对 split.source；用全 B 的 partition 后截 H₁，保持图序。禁止用 GT 建立源间关联。
- 候选字典按 stem 存不定长行 `[类别,cx,cy,w,h,原分]`，归一化。先验全键集、合法数值及行数；F/R/D/I 为 700，J/V 是 363。预留稳定身份 (源,stem,原行号)，经 `unpack` 与同类 NMS70 后同步携带，重复行按真实保留索引追踪，不能唯一定位即停。不能按 donor 排名替代源行号。

## 直接复用的调用顺序（库接口，不运行历史 CLI）

1. GPU 隐藏、数值库各 1 线程。将 d 放到 Python 路径首位，只从对应 [score.py](https://github.com/luqie0106/multimodal-object-detection/blob/1cc2b9597804afaf79e9d949ab7b6a62ae6e4ac7/research/r26_a_cfmrc/score.py#L1-L45) 导入为 cf，核对模块文件来源。继承其 `cf.gt/names/fold/gr/weights` 及 `ledger.Counter` 注入。严禁调旧 preflight、arm、finish 或跨域 CLI。用 `cf.c.candidates(path,cf.allnames 或 cf.names)`，再按 cf.names 取 H₁。**不要用 cf.bank 提前截断**；单模报告用 `cf.top_predictions`。
2. 执行配对规则后逐图 `refs,members,err=cf.c.trace([Z,R,D],[2,4,4])`，两表同步截前 100。[trace](https://github.com/luqie0106/multimodal-object-detection/blob/29baa927b819120b4062971ae5450a7eee72eb07/research/r20_lgf/clusters.py#L33-L56) 的成员行为 `[cls,q=score×w,w,stream,x1,y1,x2,y2]`，无原生索引，需用来源及裁边后值与保留身份一一核实。WBF 置信度为 min(1,mean(q)×min(3,簇行数)/10)，不是逐模型去重后计数。几何对照 `Δb=Σ_F qᵢ(b'ᵢ−bᵢ)/Σ_全簇 qᵢ` 来自固定加权分母，只有匹配坐标改变；原簇不动、替代为自身时应恢复原 AP。trace 对照原 WBF 偏差 <1e−6。
3. 按原图序构造 pred。用 [cf.ledger.eval_exact(cf.gt,pred)](https://github.com/luqie0106/multimodal-object-detection/blob/29baa927b819120b4062971ae5450a7eee72eb07/research/r20_lgf/w3_coverage_ablation.py#L11-L46) 输出 metrics（比例）、winner[t][GT键]→席位、coverage[t]。对 [E05 score_competition](https://github.com/luqie0106/multimodal-object-detection/blob/f6289452a72cd1396afdca45afb356f7be72dc63/e05_competition_eval.py#L43-L124) 的 12×10 AP 逐格验证 <1e−12。按分稳定排序，同图同类按 IoU 降序消费尚未匹配的 GT，逐阈值重新匹配；AP101 使用**严格大于**采样召回点的精度包络，空类为 0。覆盖不等于正式 TP。
4. `cf.aps(pred)` 是百分数 [2,751,11]，与 ref-aps.npy、各臂 aps.npz 的 native 同形。维度分别是 12类/10类、全样本+600场景重采样+5折+145删场景、均值及 AP50…95。核验 100×账本与数组 [0,0] 最大差 <1e−8 pp，F 和 I/J/V 同历史。采用同一 cf.weights[751,363]，按每次抽样重算分母与 AP，再作向量差或逐次 max；不可平均单场景 AP。复用 `cf.describe`；绝不读原评分结果来选择规则。
5. 六个流约百万行量级，逐个解压、只保留 H₁ 必需行，不保存原图/权重副本。每份浮点64 AP 表约 129 KiB；匹配席位每阈值最多 2648 个，行表/簇关系压缩落盘。预算见主协议 §4，任何资源或身份风险即停报。

## 后续独立方案不能混用这些标签

仅 [V-STRIP](VISUAL.md) 若另行批准才需要 B700 图像与以下旧局部标签。[R29 原始复用核验](https://github.com/luqie0106/multimodal-object-detection/blob/161407884f6547e933d15b3150778ac05d1241b5/research/r29/r29.py#L39-L62) 从 P.trace、P.features、T.gt_index、T.actions 恢复 W0 原行，核对 `r28-k-local-response-20261216/local_table.npz`（SHA `a389c9bc8246b816f44646461fc390e23b154f23bad49b73f0b6405f62ba1e65`）的 stems、row、fold、axis、action、W0、candidate（展开 13071×8×4）、delta_tp_across_t（13071×8）及 baseline_tp。[R29 索引](https://github.com/luqie0106/multimodal-object-detection/blob/161407884f6547e933d15b3150778ac05d1241b5/research/r29/evidence/a/assets.txt)：opportunity.npz 的 z 与 bounds.npz 的 action_changes[13071,8,10] 按阈值求和核对。只作训练折标签和机制诊断，不作部署输入、不套用到换源后的新簇；正式效益必须重跑 E05。新增量是原图局部视觉证据，不是重训旧表。RF 新种子另缺实际权重和预测，需单独 GPU 批准。
