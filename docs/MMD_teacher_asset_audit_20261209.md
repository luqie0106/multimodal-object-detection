# 异构教师缓存与 Final60 学生基线审计

日期：2026-12-09。元数据阶段只读最新可见 `origin/main` 源码/回执和天选 Linux 上列明的少量资产；没有加载 checkpoint、运行模型、打开候选数组、读取图像/标签或调用 GPU。随后按独立诊断合同读取了指定 H600 候选缓存和固定 H600 GT，做 GT 几何机会分析；未读取图像，不推理、不评分 AP、不训练。H600/Test1000 预测未被作为训练监督，Test1000 内容未读。

## 决策结论

在检查过的 `runs/ops/r38-c3`、`runs/ops/r38-round8-production/cache`、R43/R45 生产目录、`runs/val/mmd-r26` 和 R24 几何缓存中，没有找到完整的 Train1400 教师预测响应缓存。目录名检索也没有发现 `teacher`、`train-pred`、`pred-train` 或 `train-cache` 路径。结论限定为“限定范围内未发现”，不声称远端整个 `runs/` 树不存在其他未知缓存。

目前能复用的是 H600 候选和评分回执，不是训练监督：它们保存后处理后的类别、分数和坐标，通常没有完整 `[300,12]` logits、query identity、独立质量响应或四边 FDR 分布。不得把这类行记录重新命名为 logits 或分布。需要完整响应蒸馏时，至少要对所选的两个异构家族各自运行一次 Train1400 推理；只生成已批准的教师，不重推全部模型。

教师票数按家族计。YOLO 多视图是一家；DEIM、DEIMv2、D-FINE 及其派生共享 query/回归路线，C4 仍按一个家族处理。学生及 C3/RPSB 同源后代不作为自己的教师。R45 `Best` 由 H600 选轮，不作为首轮无偏教师；`Final72` 是固定终点。与主控当前约定一致，RF/LT/C4 每家族最多一票，首轮至少覆盖两个家族。

## 可复用资产与缺失字段

| 家族/模型 | 可核验的既有缓存 | split 与契约 | 蒸馏可用性 |
|---|---|---|---|
| DEIMv2-X C3 Final100 | `runs/ops/r38-c3/endpoint/candidates.json.gz`；candidate SHA `168e1c920eed4ef801ebb4ce8435debaf43f839ab4abf1fce173bd291466d9cc`；checkpoint SHA `cb8e887c7579c86ac440701591efd98abe182de867f286fae692eb06d43841be` | H600 600图；RGB 1024、FP32、native query-class top300、无 NMS、裁剪后的原图归一化 cxcywh | H600 可做留出评估，禁止训练监督。当前 cache 不保留完整 logits、query ID 或 FDR 分布。模型在 Train1400 训练，Train1400 输出会是 in-sample。 |
| D-FINE/DEIM-D-FINE-X C4 Final100 | `runs/incoming/r43-c4/endpoint/candidates.json.gz`；candidate SHA `875e5e7a9f569e150c9606fedb6a87e922781157d28b7b8150b2d7eb4d183e08`；checkpoint SHA `ce9127da2f044c1d6c0602391f1267d1abe604c5b0be99f141c9cb838175d12c` | H600 600图；RGB 1024、FP32、unit-range、query-class top300、无 NMS；Train1400 训练 | 只能复用候选几何和分数做分析。当前导出回执未保存 logits、query identity 或边分布；C4 与 DEIM/D-FINE 合并计一家族。 |
| RF-DETR Final100 | 原生 H600：`runs/val/mmd-r12-rf-native/job-20261128-210723/result/candidates.json.gz`，SHA `afc2e94e017b341907d0b561b46605389bbadae357856c92a29abfc5b83af895`；旧 predict cache：`runs/val/mmd-r12-jobs/job-20261128-201216/rf-candidates/candidates.json.gz`，SHA `3ba07edcd40f3afb9effd5c0b2e1a529e477b45a14328f21ebed06b09b2b2702` | H600 600图；原生验证为 1024、aspect-preserving padded 输入、native autocast FP16；旧 predict 导出为 FP32。Train1400 训练 | H600 rows 仅是候选响应，query ID 与 logits 未进入导出缓存。两份报告的前处理不同，不能混合或把 score 当 logits。 |
| LT-DETR Final72 | `/mnt/mmdtraining/r45-large-1616-01/endpoint-final/candidates.json.gz`，SHA `c97cd7e69eadae23276f79ab63069b0791ab165762d7bc0f74fdeef814cbe4dc`；checkpoint SHA `348aa4ad93ef6cababcab583367060dfc5017ace8be4068b5df5f9a26389dcfe` | H600 600图；RGB 1024、FP32、topk=None，导出最多 300×12 类响应、无 NMS。`Final72` 固定终点 | 与其他缓存不同，sidecar 的 `emitted_rows` 显示 **600/600图恰为3600行**；固定 exporter 按 query 外层、class 内层输出 sigmoid(raw.logits) 与每 query 共用框。可严格按连续12类恢复 H600 `[300,12]` sigmoid 概率和300框，但无显式 query ID、pre-sigmoid logits、FDR。仍是 H600，不是训练监督；Train1400 还需另行导出。 |
| LT-DETR H600 Best | `/mnt/mmdtraining/r45-large-1616-01/endpoint-best/candidates.json.gz`，SHA `47fb54e05e2ac2791a36b35351096a55f996482a4f40180a369b44e5ead78c25` | H600 600图；同为 RGB 1024、FP32，全 query-class、无 NMS | checkpoint 明确为 `h600-selected-best`，有 H600 选轮偏差；首轮教师集排除。 |
| RGB-only / RPSB Final60 | 单模型 H600 导出路径、SHA 和评分见下表与原始 receipts | H600 600图；1024、FP32、top300、无 NMS；导出行是 `[class,cx,cy,w,h,confidence]` | 它们是学生比较对象，不是教师缓存；没有 query ID、完整 logits 或边分布。 |

R24 的 `data-features-A/B` 是固定候选/合成几何扰动上的外观特征缓存，不是 detector class response。R26 原生查询及 association 资产是 H600 诊断，也没有 Train1400 教师响应。R43/R38 的 Test1000 路径仅从目录名排除，未打开文件内容。

这些预测模型本身多数用 Train1400 或更大训练集训练。重新对 Train1400 推理后得到的教师输出会带有训练内拟合；GT-aware 筛选必须保护 GT 正确目标，不能用教师共识覆盖 GT，也不能将 H600 选轮反馈伪装成训练外验证。

## Final60 学生与单模型能力

数值来自 `post-rgb/attempt-01/score/score.json` 和 `post-rpsb/attempt-01/score/score.json`，两份回执都标注 “H600 single model; CPU; no Test1000”。以下使用固定 NMS70 比赛 single-model 口径；C3 使用相同 endpoint 的既有 H600 evaluation report。H600 有长期选型偏差，数值仅作描述，不是 leaderboard 预测。

| 模型 | H600 mAP50–95 | AP90 | AP95 | 备注 |
|---|---:|---:|---:|---|
| C3 DEIMv2-X Final100 | 54.14872 | 26.14554 | 8.13817 | Train1400 Final100 初始化母体 |
| RGB-only Final60 | 55.97215 | 26.87378 | 10.61045 | 42,000 updates，batch 2，BF16 |
| RPSB Final60 | 55.93847 | 27.12284 | 11.29747 | 同样 42,000 updates；IR real 与 zero/shuffle 的 H600差异近零 |

RPSB−RGB 的 mAP 差为 −0.03368pp，既有 scene-bootstrap 95% CI 为 [−0.833,+0.447]pp，跨零；AP90 和 AP95 点差分别 +0.24907pp、+0.68702pp。不得以 AP90/95 的点差单独宣布 IR 内容增益。RGB-only Final60 checkpoint SHA `20c9039fcb23301f96a09cf732021dc6320163c7b8f7eaf26fae11874b4077e1`；RPSB Final60 SHA `9b33d6f1aee407a664c8968e5c04da6a8523bb67d66a095f1f0672af9e752098`。

RGB-only 正式训练 60 epoch / 42,000 updates，完整 wall 13,525.56s；epoch 60 约 217.17s，平均 optimizer update 0.2986s；峰值 allocated/reserved 为 2,976.77/3,304MiB。该数是学生训练吞吐，不能代替异构教师推理时间。

已存在但后处理不同的单模型结果另作背景：C4 的既有 NMS70/Top100 H600 score 为 mAP 52.92028、AP90 24.60788、AP95 9.20159，与 Final60 single score 同属 H600 NMS70口径。LT Final72 的原 H600 evaluation 报告是 global confidence top300、无 NMS：mAP 52.80630、AP90 23.23257、AP95 7.81712；该分数与上表不直接比较。不会为本审计重评分。

## 真实导出成本回执

| 教师 | H600 导出回执 | 实测时间 | 可用于 RTX 5050 预算吗 |
|---|---|---:|---|
| C4 | 600图；1024 FP32；117.86184s；`cuda:0`；PyTorch 2.1.2+cu121、torchvision 0.16.2+cu121 | 约 5.09 图/s 的端点 wall | 不能直接外推：sidecar 没记录 GPU SKU，且运行环境早于当前天选环境 |
| RF-DETR | 600图，其中 594 张新 CUDA 图、6 张复用六图审计；1024、native autocast FP16；完整 job elapsed 32,811.30s | 约 9.1h job wall，不是纯模型 forward timer | 不用于推算；报告未给 GPU SKU，也不能把整段 job wall 当吞吐 |
| LT-DETR Final72 | 600图；1024 FP32；sidecar 未写 export elapsed | 未测 | 其 `evaluation-final/report.json` 的 421.18s 是 CPU 评价、gpu_forwards=0，不能冒充推理时间 |

随后在天选 RTX 5050 上完成了 LT 和 C4 各 8 张固定 Train1400 首图的成本准入。二者 checkpoint、配置、导出代码及 manifest SHA 均与冻结回执匹配；两臂均 FP32、1024、batch 1。TX checkout 当时为 `main` HEAD `2083d5b92b1c7edcd2a7e19880832fbc9caa95e1`，`origin/main` 同值，早于本任务指定的最新 main；因此这里的推理结论只由逐文件 SHA 绑定，不证明 TX 上的其他训练源码是最新。前置 GPU 检查没有发现 compute PID，只有 GNOME Shell 图形进程；Torch 报告空闲显存 7,664MiB。MemAvailable 约 12.4GiB、SwapFree 约 10.3GiB、memory PSI avg10 为 0。轻量导入检查确认 `cv2 5.1.0` 与 LT loader 可用，Torch/CUDA 尚未初始化；没有安装依赖。

| 教师 | 8图 CUDA forward event | 每图事件时间 | load→export wall / Python 总 wall | 峰值 allocated / reserved | 8图压缩 cache | 退出码 |
|---|---:|---|---:|---:|---:|---:|
| LT-DETR ConvNeXt Large Final72 | 6.215s | 首图 1,389.6ms；后7图均值 689.3ms | 8.656s / 11.326s | 1,773 / 2,440MiB | 229,466B | 0 |
| DEIM-D-FINE-X C4 Final100 EMA | 1.840s | 首图 965.5ms；后7图均值 125.0ms | 3.927s / 5.029s | 632 / 766MiB | 232,875B | 0 |

累计 forward event 为 **8.055 GPU 秒**，两进程总 wall 为 16.355s；每个 smoke 的 60s 墙钟上限均未触发。stdout/stderr 分离到 TX `runs/ops/heterogeneous-kd-20261209/`，两次成功运行的 stderr 都为 0B。首个 LT launcher 因 stdout 重定向目录尚未创建而在 Python 启动前失败（launcher exit 1）；当时没有模型进程或 GPU 工作。修正为把日志放在输出目录旁边后，冻结的同一 smoke 成功退出 0。

两份小 cache 都只包含 `[8,300,12]` 类 logits、sigmoid 概率、`[8,300,4]` 框、输出序号 0–299 和文件名；类别概率可从 logits 派生。LT 响应取 raw logits，C4 响应是配置模型的 `pred_logits`（含配置中的 LQE 输出路径）；两者都没有单独质量响应或 FDR 分布。这里的序号是原始输出顺序，不是可跨输入证明稳定的实例身份。模型没有接收标签，cache 也没有传入训练；COCO manifest 为取得图片列表而解析，annotation records 未索引、传给模型或用于构造输出。未读 H600/Test1000，也未生成完整 Train1400 cache。Cache 仍留在 TX 忽略的 `runs/` 下，本地只归档 report JSON；报告 SHA、cache SHA、路径与退出码见 [执行回执](evidence/heterogeneous_kd_20261209/teacher_train8_smoke_execution.json)、[LT回执](evidence/heterogeneous_kd_20261209/lt_train8_smoke_20261209.json) 和 [C4回执](evidence/heterogeneous_kd_20261209/c4_train8_smoke_20261209.json)。

最初两个 8 图成本 smoke 按各自冻结导出管线处理输入：LT 用 PIL 解码后通过 OpenCV `INTER_LINEAR` 调整到 1024；C4 用 torchvision PIL bilinear resize。它们的 cache 不保证逐像素同视图，不能直接当作一组严格同步的异构 KD 响应。随后按主控选定的学生原生 PIL/torchvision bilinear 合同完成独立的 2 图 shared-view 重前向，见下节。该额外前向不修改原 8 图 cache，也没有生成全量 Train1400 cache。

### 两教师 exact-view 小样本复核

新脚本 [teacher_shared_view_smoke.py](https://github.com/luqie0106/multimodal-object-detection/blob/e91da85/research/heterogeneous_kd/teacher_shared_view_smoke.py) 从 PIL 解码两张图片，只执行一次 torchvision bilinear 1024 resize，保存公共 `[2,1024,1024,3]` uint8 RGB 数组，然后将相同数组及其预归一化 float32 CHW 表示依次交给 LT 与 C4。LT 单独套用 `model.image_normalize`；C4 保持 unit-range。两次前向共 2.385s CUDA event、8.792s 总墙钟；退出码0、stderr 0B。LT / C4 的 event 分别为 2.084s / 0.300s，峰值 allocated/reserved 分别为 1,797/2,464MiB 和 646/774MiB；此结果用于同视图对齐，不用于替换原 8 图吞吐基线，因为 C4 已在同一进程内经过 LT 运行而预热。

公共uint8数组只在 TX 的 `runs/ops/heterogeneous-kd-20261209/shared-view2/canonical_rgb_uint8.npy` 保存，形状 `[2,1024,1024,3]`、大小 6,291,584B、SHA256 `b07399b5de407ba7edec44ef31949e5151d6e785205ae0bda779bc5cbbc21f1c`。两张图的uint8 SHA分别为 `ad19f94e79597eb036771992dbae0c61ab3f3067c7a86642f0d6420c4a63913f`、`fe9c358b278d4e03e269164eb47c152ac179ce43640d9a0f73fa8ead5272241a`；预归一化 unit-float CHW SHA分别为 `a819daeda697a12b64224b9b46367848ff14b9b70c4b0be7f65358280fdce23c`、`50f6661e65691cf3d4af403b914e1f244dc7263777a7fed41a303fca720e75a4`。两份 NPZ 均带有相同的每图uint8 SHA；单独以 NumPy 重读共享数组和两个 NPZ 后，重算 SHA、文件大小、形状、类别响应有限值、文件名次序及 query ordinal 0–299 均一致。

LT / C4 cache 路径为 `shared-view2/LT/lt_train2_responses.npz`（58,657B，SHA256 `6006c74753ae3b63c3d8b26910396366bb6e7c213ce78955d5f79c87e3ced68f`）及 `shared-view2/C4/c4_train2_responses.npz`（59,827B，SHA256 `391d9edfa201c21b4a70d0512b05066c2ae9553d2980167ddd2895bf9733d70c`）。执行报告 [teacher shared-view run](evidence/heterogeneous_kd_20261209/teacher_shared_view_train2_20261209.json)，launcher/source 绑定回执 [shared-view execution](evidence/heterogeneous_kd_20261209/teacher_shared_view_train2_execution.json)，独立的 CPU-only 数组复核回执 [shared-view validation](evidence/heterogeneous_kd_20261209/teacher_shared_view_train2_validation.json)。缓存仍只存于 TX；本地仅保存元数据。

这证明两教师使用了相同的 resize 后 RGB 输入；不证明学生训练 loader 或随机增强与此输入完全一致。KD worker 仍需在 CPU 上逐字节核对学生的原生 PIL transform，并为训练增强定义可同步处理的教师/学生视图，再将这些 cache 用于任何蒸馏实验。此次 shared-view run 与两项 8 图 smoke 的合计 CUDA forward event 为 **10.440秒**，远低于原120秒低成本 GPU 窗口；没有启动训练或全量推理。

按 8 图观测做敏感性估计：以首图后 warm forward 的时间外推，LT / C4 完整 1,400 图约 965.7s / 175.8s，即两家共约 **19.0分钟 CUDA forward event**；把 8 图均值直接线性外推则约 **23.5分钟**。这是 GPU forward 的计划估算，不是完整数据集跑测；图像读取、checkpoint load、序列化和 cache I/O 会增加端到端时间。对于 Train1400，单存 class logits（或 sigmoid）与框的 FP32 数值负载是 25.63MiB/教师；若像本次小 smoke 一样同时存 logits 与可派生概率，则为 44.86MiB/教师，另加 query 序号和文件名。缓存不含 FDR 时无需采用 237.08MiB/教师的“class response+box+四边分布”估算。实际 8 图压缩文件的线性放大只适合作粗略存储参考，不能替代完整 cache 实测。

该成本门只覆盖两个教师各 8 次前向，没有授权或启动全量教师缓存生成、蒸馏训练或正式训练。

FP32 原始张量的存储估算（不含图像、临时张量、索引/压缩）为：每图 `[300,12]` 类响应 14,400B、`[300,4]` 框 4,800B、`[300,4,33]` 边分布 158,400B。Train1400 上一个类别响应矩阵加框约 25.63MiB/模型；支持四边分布的教师合计约 237.08MiB/模型。两家族各含分布约 474.16MiB；三家族约 711.24MiB。数值是形状算术估计，不是目标机实测占用。LT 现有 H600 缓存能恢复 full sigmoid probability 矩阵，但只覆盖600张 H600 图片；它不是可复用的 Train1400缓存。

## 既有 GT 诊断和复用入口

Final60 的 GT-wise互补性摘要在 `docs/evidence/rpsb_final60_complementarity/report.json`（branch `origin/research/rpsb-final60-joint-20261208`），函数入口为 `research/rpsb_final60_complementarity.py::best_per_gt`。它保存阈值覆盖计数、误差相关和分位数，没有落盘逐 GT IoU 残差向量。R45 strong-pool 的既有 stage 文件 `runs/ops/r45-strong-pool-20261207/attempt-01/results/V36/R45Final/stage_gt_quality.jsonl.gz` 与 `R45Best/stage_gt_quality.jsonl.gz` 已有候选质量摘要，但不是 RPSB 对 LT/C4 的配对残差向量。

固定 RPSB single score 入口是 `research/rpsb_post_score.py`：只读取 H600 的冻结 manifest/GT，使用 `mmd_r38_r39_v16.json`、`research/r45/evaluate.py::validation_images/checked` 和 `research/r38_r39_evaluate.py::truth_inputs`，真值共 4028 个 GT、12 类。候选来源已固定在本报告表内；脚本不读 Test1000。若只做 teacher-v-student GT-wise 几何诊断，可从这些已有 H600 candidate banks 加该固定 H600 truth reader 计算，结果仍是留出诊断，不可回灌训练。

## 有界 H600 teacher-student 几何诊断

主控指定的 `research/heterogeneous_kd/diagnose_h600.py` 仅复用已存在的 RGB-only Final60、C4 Final100、LT Final72 三份 H600 候选、4028 个固定 H600 GT，以及已完成强池的 `V36/R45Best/stage_gt_quality.jsonl.gz`。检查时按 SHA 绑定三份候选和 stage 文件；没有运行融合/AP/推理。

LT 报告虽然不含显式 query id，但这批 sidecar 显示每张图恰好3600行。固定 exporter 的循环次序为 query 外层、class 内层；脚本逐图验证每12行类别次序为0到11且框完全相等，再恢复 600×300=180,000 个“类别概率+共享框”组。缓存值是 sigmoid 概率，不是原始 logits，也没有 FDR 或独立 query-id 字段。该检查只读 H600 候选作评估，输出明确标为不可作训练监督。

按每图最多300个 query-class 候选的相同预算，教师联合覆盖了学生未覆盖的 GT 数量如下。GT-best IoU 允许一个预测重复服务多个 GT，是乐观几何存在性，不是一对一 recall，更不是 AP 或蒸馏收益。

| IoU 门槛 | 学生未覆盖 | C4/LT联合覆盖这些学生漏项 | 学生与教师都漏 | 原始强池无候选 | 教师联合超原始强池 | LT全3600行较Top300额外覆盖 | 全行额外超原始池 |
|---|---:|---:|---:|---:|---:|---:|---:|
| .50 | 145 | 86 | 59 | 13 | 0 | +5 | 0 |
| .75 | 1,127 | 479 | 648 | 261 | 20 | +9 | +2 |
| .90 | 2,796 | 545 | 2,251 | 1,771 | 71 | +5 | +5 |
| .95 | 3,555 | 310 | 3,245 | 2,904 | 49 | +4 | +1 |

这里的“原始强池无候选”是无条件统计 `max(old_input_union, r45_raw) < threshold`。旧 score-route triage 的 13/254/1749/2887 只数这部分中 `quality.top100_added < threshold` 的 GT。对相同的冻结 stage quality 流式核验后，raw-pool低于阈值但 `top100_added` 已达阈值的差集为 .50/.75/.90/.95 的 **0/7/22/17**。因此本表的1,771不是1,771个最终池漏检；“教师联合超原始强池”也只相对原始输入并集，可能包含已由后处理/WBF覆盖的 GT，不能当作可兑现的新候选数。核验回执见 [pool denominator audit](evidence/heterogeneous_kd_20261209/h600_opportunity/pool_denominator_audit.json) 和 [run receipt](evidence/heterogeneous_kd_20261209/h600_opportunity/pool_denominator_run_receipt.json)。

严格定位新增机会主要在中/大目标：IoU .90 下教师联合覆盖了 medium 254、large 270 个学生漏项，超出原始强池分别40和26个；IoU .95 分别覆盖78和227个，超池22和26个。这只是可用几何，未证明类别概率排序、GT感知筛选后仍保留，或训练后能学到。

在学生与教师均达到 IoU .50 的交集上，归一化四边残差呈现明显共同方向：LT同向率 88.27%（3,752 GT）、C4 89.42%（3,649 GT）；四边相关系数分别约 [0.571, 0.608, 0.573, 0.561] 和 [0.582, 0.642, 0.620, 0.585]。另按 GT-best 同类 IoU 比较，教师的最高IoU比学生高至少0.02的 GT 数量为 LT 1,323、C4 1,566；学生高至少0.02的分别为1,536和1,253。这两组统计是定位覆盖差，不是边坐标误差阈值。因此 teacher 框优于学生的选择性几何监督有一定机会，但共同残差仍强，不能直接复制教师误差。

该小报告的机器回执为 [h600_opportunity/report.json](evidence/heterogeneous_kd_20261209/h600_opportunity/report.json)，SHA256 `71d235aaa97e91ca13d86cb8b67f83b34b9f9e1c9161f1e82400a121e026883c`。任务退出码0，14.134秒，systemd峰值约1.2GiB、Swap 0，使用 2GiB/60s 上限。完整4个本地回执文件已与TX逐一SHA相等；没有命中 resource limit，也没有复跑旧 attempt。

## 回执与复现范围

小型原始 sidecar、单模型 score JSON、训练完成标记和R45/C4/RF端点报告逐项 SHA256 核验通过，归档清单见 [source receipts manifest](evidence/heterogeneous_kd_20261209/teacher_source_receipts_manifest.json)，文件副本见 [source receipts](evidence/heterogeneous_kd_20261209/source_receipts/)。原 tar 已移出工作树到 `/private/tmp/teacher_source_receipts_20261209.tar`，SHA256 `04866089a7d6e572919380fe522aafa1fd43c602543ae92e157b06d3c16a72b6`。未包含模型权重、预测数组或数据。

静态来源回执由 [`audit_assets.py`](https://github.com/luqie0106/multimodal-object-detection/blob/e91da85/research/heterogeneous_kd/audit_assets.py) 生成；它只读版本化收据，并在输出路径已存在时失败，避免覆盖。天选元数据审计、原始 endpoint/score receipts 与 CPU 几何诊断分开保存：机器清单在 [teacher_tx_inventory.json](evidence/heterogeneous_kd_20261209/teacher_tx_inventory.json)，原始 sidecar 副本及 SHA 在 [source receipts](evidence/heterogeneous_kd_20261209/source_receipts/)，几何结果在前述 `h600_opportunity/report.json`。元数据阶段没有逐图验缓存行；LT完整类概率分组则由后续诊断依据源循环合同和H600行数逐项检查。
