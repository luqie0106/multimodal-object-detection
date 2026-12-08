# 空间信息保真与 RGBIR 机制验证：执行记录

实验组 ID：`spatial-rgbir-20261207`。本轮使用描述性子 ID，未占用其他 Agent 的 R48 等编号。当前生产最佳 V36=60.1% 为用户提供的线上结果；H600 数字另列，不用于测试集调参。

## 运行环境与边界

已直接连接 `ssh tx`，主机 `luqie-TX-linux`，项目 `/home/luqie/projects/mmd`。2026-12-07 首次检查时 RTX5050 Laptop 8GB 正由 R45 正式训练占用：GPU100%、显存7366/8151MiB；没有启动新的 GPU 任务或终止任何现有任务。Linux 内存约14GiB、available10GiB，系统盘227GiB空闲；R45 NTFS训练卷23GiB空闲、占用96%。新增产物放系统盘，CPU限定6/7、nice19、数值线程1并与已有任务协调。

本地 main 为 `f0cc162ae862d7a52050e74825d1337f2f845e80`；已刷新 origin，队友分支最新 `d7001d44831c521714ac66506766d2f8c76b7a11`，其中 `8b5eaf4` 提供 R10 边界对照修正。`upstream` 仍指官方基线。天选是既有文件同步工作树，Git HEAD `2083d5b` 且大量既有dirty/untracked，不能把这个旧提交当作实际源码身份；各实验用源码、输入、配置和产物 SHA 另行绑定。没有重置或覆盖该树的既有修改。

## R47 完整结果已读取

天选 `runs/ops/r47-prep-04/complete.json` 确认26阶段全部退出0，整链7447.075秒。已读取完整 H600 五臂评分 JSON，而非仅 GitHub 或八图摘要。原始证据本地保存在 `runs/ops/spatial-rgbir-20261207/evidence/r47-h600.tar.gz`；可提交的机器可读汇总为 [r47-reviewed-results.json](evidence/spatial_rgbir_20261207/r47-reviewed-results.json)，包含每类AP和高IoU留存原始统计。

下表是历史 **V30 no-Full** 固定32维OOF池，Final100以权重4替换Best槽、C4权重4。它不是V35～V38的最终强池验证。AP为百分数，差为相对同CPU actual的百分点。

| 臂 | 单模型mAP | 固定池mAP | 池ΔmAP | 池AP75 | 池AP90 |
|---|---:|---:|---:|---:|---:|
| actual | 54.76163 | 59.7439 | — | 63.7666 | 28.1383 |
| off8 | 54.78613 | 59.8463 | +0.1024 | 64.1066 | 28.2033 |
| off16 | 54.67082 | 59.8275 | +0.0836 | 63.8936 | 28.2323 |
| off32 | 53.45040 | 59.6653 | −0.0786 | 64.1516 | 28.0743 |
| biasfix | 54.74117 | 59.7961 | +0.0522 | 63.8026 | 28.2033 |

这些是小幅、依赖池组成的敏感性结果：修正bias并未提高单模型总AP，关闭不同尺度也并非统一有利。不能由实现问题推导修复必涨分，不能据此启动长训。完整高IoU机会大量未保留到最终top100，详见机器汇总和后续专项审查。首图原生/插桩一致不等于全H600重复导出逐框复现；历史GPU与本次CPU也有候选排序和数值差异。

新增四代理复评已完成20/20臂、exit0，耗时1446.9秒。V36/V37严格替换已有Final×2槽；V35/V38无Final槽，以下为Final100替Best×4的donor敏感性实验，不能冒称对Best79的直接干预。四池均完成，没有因首批结果不佳跳过其他上下文。

| 代理 | actual mAP% | off8 Δpp | off16 Δpp | off32 Δpp | biasfix Δpp |
|---|---:|---:|---:|---:|---:|
| V36 Final2 | 59.9846 | +.0125 | −.0416 | −.0582 | +.0141 |
| V37 Final2 | 59.9484 | +.0284 | −.0211 | −.0427 | +.0137 |
| V35 Best-slot donor | 59.8126 | +.0936 | +.0812 | −.0292 | +.0365 |
| V38 Best-slot donor | 60.0617 | +.0348 | +.0421 | −.1669 | +.0248 |

biasfix在V36/V37的IoU≥.90最终GT覆盖均为新增1、损失1；off8虽mAP微正，两池该覆盖均为新增1、损失8。AP变化不等于新增严格IoU覆盖，不能据小幅总分提高认定定位改善。完整AP50/75/90/95、每类AP、各阈值新/失覆盖及来源限制见 [R47四池专项报告](MMD_spatial_rgbir_r47_review.md)。本轮未计算新池bootstrap CI，亦未做完整H600同后端重复导出或独立池逐框exact replay。

## R10 资产与只读磁盘检查

准确原始缓存为 `route2-r10-a1-tile768.raw.json.gz`，991,800行，SHA256 `399e1da09c1004da3d4e3db0287d86884ad3bf804b4536ceb18f121fa43e7c78`。它属于队友 route2-R10，不是主线同名YOLO/RT-DETR R10。旧R4B缓存已经过滤和NMS，不能替代这一原始文件。

已按用户授权在天选检查 `lsblk -f`、`findmnt`、`blkid` 和现有Windows卷。复用 `/mnt/windows` 的只读NTFS根挂载，精确 `mmd-data/r10_cands` 路径不存在；`/mnt/mmdtraining` 是同卷 `/MMD-Linux-Training` 子目录的既有rw挂载，未调整它。四个既有外置NTFS卷也未发现目标目录。唯一未挂载NTFS约963MiB，GPT类型为Windows Recovery；当前用户无法无交互sudo，未尝试挂载或绕过权限。没有格式化、修复、解除休眠或写Windows分区。

完整磁盘检查原件为 `runs/ops/spatial-edge-20261207/storage_inventory.txt`。磁盘搜索已停止。随后用户提供可用源连接并明确禁止Mac中转，已由**天选直接从AutoDL拉取**15项候选/sidecar/源码及2项场景/manifest补件，退出0，保存在天选 `runs/ops/spatial-edge-20261207/inputs/`；完整性、991800行及窗口元数据审计exit0。传输回执为 `inputs/transfer-receipt.json` 及 `supplementary-receipt.json`。没有把候选传回Mac，没有将凭据写入项目或回执。

原始 `r10_fix.py` 的完整600场景draw回放现已结束、exit0，结果在天选 `runs/ops/spatial-edge-20261207/r10-replay-01/results/r10_fix.json`。A0 mAP50–95=50.0677%；B0相对A0 −1.6476pp、CI[−4.1200,−.1968]；B1 −1.0862pp、CI[−3.6011,+.2197]；B2 +.2017pp、CI[−.9124,+1.0241]，但AP90仍−1.0470pp。旧对照及CI已真实复现，B3直接复用，未重复计算。

B3已在同一单模型H600上完成（exit0，85秒，CPU5，无GPU）：B3 mAP50–95=50.3782%，相对B0 +1.958pp、CI[+0.971,+3.672]，但相对A0 +0.311pp（CI[−1.459,+1.288]）、相对B2 +0.109pp（CI[−1.054,+0.664]），均跨零。B3删除了47581个无锚点且边不可恢复的簇（17.2%），因此增加了同删除集合保留B0坐标的B3dropOnly对照：仅删除就得到B0→B3增益的约76%（+1.498pp），坐标贡献+0.460pp（CI[+0.024,+1.183]），高IoU定位增益在坐标侧（AP95 +3.08pp，IoU.95命中+44/−2）。B0→B3增益约60%来自tricycle一个稀有类。结论：能修复B0的切缝损伤，但不能据此称切片路线有效。V35–V38强池（H600代理，B3作为权重1的额外WBF流，冻结OOF头，基线复现）：B3 Δ为V35 +0.001、V36 +0.024、V37 −0.032、V38 +0.059pp，CI全部跨零；B3相对B3dropOnly≈0，说明单模型的坐标收益在强池中基本消失。按生产准入标准，V38（其次V36）可作试验性配方候选，不宣称稳定增益；提交需D-FINE-L整图+切片Test1000推理（GPU，未排程）。详见专项文档。

## R45、矩形输入与 RPSB

R45真实进程属于系统级 `mmd-r45-nvme.service`，MainPID9337、训练PID9349；实际入口 `/etc/mmd-r45-nvme/run.sh` SHA256 `dd81b91a32ca9ce780ffd0bb5c857a085d15a786653bc5f4c885cfd6fbc38741`。已核对原训练→Final导出/评分→Best导出/评分链，不修改它。2026-12-07 11:56:07+08观察第5698/6300次更新，最近12次中位30.073秒，仍为train；原生验证best不等于已完成统一竞赛评分。

Query诊断已在天选实际跑通历史准入四图，exit0；正式600图缓存尚未生成。没有显式Query ID列；源码和四图实物保留完整300×12行，只有完整且顺序可验证时才能使用原生数组ordinal。缺失数据不能由CPU服务补回。独立有界CPU后续服务只在原正式链全部完成后读取现成缓存。详见 [Query预算专项记录](MMD_spatial_query_budget.md) 和 [四图机器回执](evidence/spatial_rgbir_20261207/query-admission4.json)。

矩形CPU入口已核清冻结C4位置编码和anchor缓存语义，attempt05现由独立systemd服务在CPU6运行，阶段输出即时写入；此前4次失败证据完整保留。当前未取得完整准入回执时不宣称通过，更不直接跑GPU全H600。RPSB已修正旧文档错误：此前是合成128输入、融合特征平方均值和人工语义探针反传，无criterion、无optimizer；并非真实检测loss首步/第二步训练。详见 [矩形/RPSB审计](MMD_spatial_rgbir_rect_rpsb_audit.md) 和 [修正后的RPSB准入说明](MMD_RPSB_preflight.md)。按用户节约额度指令，RPSB只完成代码准备，真实1024两update、GPU显存及矩形GPU全H600留后续，未排队新GPU任务或长训。

## 统一决策表（持续更新）

| 研究方向 | 基准结果 | 实验结果 | 强池净增益 | 实际成本 | 证据强度 | 后续决策 |
|---|---|---|---|---|---|---|
| R47 bias及多尺度干预 | V36/V37 noFull实际基准59.9846/59.9484% | 四池20臂完成；biasfix对两原Final槽+.0141/+.0137pp，off32四池均负 | 微弱正向；V35/V38是donor探针，非Best79直接干预 | 新CPU评分1446.9秒，无重推理 | 完整600图/四代理，缺CI与独立exact replay | 记录小正向，不称稳定生产收益，不启动长训；冻结off32关闭负结果结案 |
| R10逐边可见性 | B0/B1/B2及600draw CI已完整复现，exit0 | B3 50.3782%：+1.958pp vs B0（CI不跨零），vs A0 +0.311、vs B2 +0.109（CI均跨零）；仅删除+1.498、坐标+0.460 | 见上：V38 +0.059、V36 +0.024、V35 +0.001、V37 −0.032pp，CI跨零 | CPU 85秒，无GPU | 单模型单holdout，探索性；B0/B2/A0与已完成回放差0.0pp | 不宣称切片路线有效；V35–V38不据此推断 |
| 1344×768等预算输入 | 冻结C4 1024×1024 | 工程准入尚未完成 | 尚未完成 | 静态审查；未用GPU | 工程证据待补 | 先动态形状及小样本准入，再决定全H600 |
| RPSB真实检测训练 | 合成128模块smoke exit0 | 真实1024、真实标注、配置内DEIMCriterion的两次优化器update通过(attempt05,exit0)；batch1,峰值已分配2783MiB/保留2910MiB | 算法收益未知，未评分 | 约7秒GPU | 工程准入,非收益证据 | b2显存与吞吐未测；不开长训，等授权 |
| R45正式评分 | 正式训练仍在进行 | 原有自动导出/评分链完整 | 尚未完成 | 不打断原训练 | 实时状态证据 | 保障吞吐，训练完成后正式评分优先 |
| Query预算 | 历史四图original300 mAP .34154% | query-first300 .33057%，只作代码准入 | 尚未完成 | CPU .1644秒，RSS42.05MiB | 四图流程证据，不代表正式模型 | 原评分结束后CPU缓存诊断；信息不足则停止 |
| Patch相位、IR受控平移 | — | 未执行 | 未知 | 0 | 前置条件未满足 | 暂缓，不抢正式任务资源 |

交付边界：R10 B3单模型H600已完成；四池B3净收益NOT RUN。R45结束后已完成：C4矩形GPU全H600配对推理(−3.6pp，不进强池)、RPSB真实检测两次update工程准入(attempt05)、R47 Final100同后端GPU重放actual/biasfix(见下)。仍NOT RUN：RPSB b2显存/吞吐与收益评分、矩形重训。

## 最终验收更新

矩形CPU attempt05已完成，systemd ExecMainStatus=0、receipt passed=true。1张原始1024方形与适配后同CPU输出逐项完全一致；16张1344×768矩形均完成。总耗时86.780秒、矩形平均4.523秒/图、峰值RSS1887.74MiB。feature shapes为96×168、48×84、24×42，anchors21168。此为CPU工程准入通过，未评分AP、未运行GPU或完整H600，不能据此认定算法收益。机器回执：[rect-cpu-attempt05.json](evidence/spatial_rgbir_20261207/rect-cpu-attempt05.json)。


## R47 同后端 GPU 重放(2026-12-07,R45 结束后)

天选 RTX 5050,FP32、TF32 关闭,Final100,全 H600(600 图,4028 GT),V30 无 Full 池 Best 槽位替换,冻结头,无 CI,不读 Test1000。四个阶段(`h600-actual`、`h600-biasfix`、`score-actual`、`score-biasfix`)退出码均为 0。

| 臂 | 强池 mAP50-95 | AP90 | AP95 | 单模型 mAP50-95 |
|---|---|---|---|---|
| actual | 59.745 | 28.139 | 9.397 | 54.765 |
| biasfix | 59.796 | 28.205 | 9.419 | 54.717 |

biasfix 相对 actual:强池 +0.051 pp,单模型 −0.048 pp。CPU 版 R47 为强池 +0.052 pp,与之吻合。GPU actual 与历史缓存逐行匹配 179,933/179,956,23 行未匹配,已匹配 IoU 中位 0.99999。这是单一 V30 池、无 CI 的微弱正向,按候选准入原则只作试验配方保留,不称稳定增益;V35/V38 的 donor 探针性质不变。机器记录:`evidence/spatial_rgbir_20261207/r47-gpu-h600-actual-biasfix.json`;启动脚本 `research/r47/launch_gpu.sh`;天选 `runs/ops/r47-gpu-20261207/`。
