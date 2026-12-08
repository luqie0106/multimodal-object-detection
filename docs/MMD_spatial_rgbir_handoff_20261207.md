# 节约额度收尾与恢复入口

状态：2026-12-07，按用户要求不再新增研究方向或子代理。已启动的独立任务由天选systemd持有，SSH退出不结束；不要重新启动已有任务或重做已完成研究。代码与本页会统一提交本地Git，用户已在最终交付明确授权提交并push当前完成部分；不自动修改生产配方。

## 已完成

- R47完整旧链26/26 exit0已审；新增V35～V38四代理、actual/off8/off16/off32/biasfix共20/20臂均exit0。新评分attempt02耗时1446.9秒，内存实测见完成回执。实际score/日志及各版本top100预测保留天选，专项报告与机器评分另见同目录文档/证据。
- R10已有缓存从AutoDL**直接传到天选**，未经过Mac。17项输入/sidecar/源码/场景文件完整；raw SHA `399e1da09c1004da3d4e3db0287d86884ad3bf804b4536ceb18f121fa43e7c78`，991800行，551切片图、49回退图，holdout SHA `eff91a912bd953f812860ab6747b2c83f575b08ac9cb68e9f9a83ef32db771aa`。凭据未写入项目或回执，本次源端SSH认证会话已关闭。
- B3逐边核心及合成契约检查已完成；实际输入审计exit0，2.18秒、峰值RSS635260KiB。raw有9条反转/零面积框、77852条裁剪前越界，必须按原B0预处理显式记账。
- RPSB旧文档证据错误已修正；真实训练入口已准备，Train1400/12类/与H600无图名重叠的只读审计通过。**真实loss两update、GPU显存和算法收益均未验证；本轮不排队或启动RPSB GPU验收。**
- R45 Query诊断已用历史4-update准入缓存实际跑通，完整Query合同和机器回执验收exit0；不是正式完训模型结果。正式H600缓存未生成时不宣称其信息完整。

## 天选已有任务与产物

项目根：`/home/luqie/projects/mmd`。先看状态、退出码和产物，再决定是否恢复；不要只因SSH无输出就重启。

| 任务 | 服务/产物 | 状态与边界 |
|---|---|---|
| R45正式训练及原评分链 | 系统级`mmd-r45-nvme.service`；`/mnt/mmdtraining/r45-large-1616-01/` | 原任务继续，未改训练/导出/评分链。完整训练目标6300 updates；正式推理/评分优先于研究 |
| R47四池复评 | 用户级`mmd-spatial-r47-pool-20261207-attempt02.service`；`runs/ops/spatial-r47-pool-20261207/attempt-02/` | 已完成20/20、exit0；attempt01解释器路径问题exit1现场保留，不要重跑 |
| R10 B0/B1/B2回放 | 用户级`mmd-spatial-edge-r10-replay-20261207.service`；`runs/ops/spatial-edge-20261207/r10-replay-01/` | 已完成、exit0，600场景draw完整；`results/r10_fix.json`。CPU7、nice19、单线程、MemoryMax3GiB；禁止重复计算旧对照 |
| 矩形CPU准入 | 用户级`mmd-spatial-rect-c4-fixed16-20261207-attempt05.service`；`runs/ops/spatial-rect-c4-fixed16-20261207/attempt-05/` | 已完成exit0、passed=true，16张矩形及1张同CPU方形精确复现通过；CPU6、1线程、nice19、MemoryMax3GiB；结果见`results/receipt.json`。01/02未用可选依赖导入失败、03软守护异常停止本探针、04错误要求重建anchors与checkpoint缓存bit相同而失败，均保留现场。05保留原square缓存，再仅重建rect缓存；不得把active当passed |
| Query正式模型后续诊断 | 用户级`mmd-spatial-query-followup-20261207.service`；`runs/ops/spatial-query-20261207/formal-followup/` | 已独立启动；最多等10小时，只在R45原链全部completed后读现有缓存，不增加GPU推理；信息不足直接失败留档 |

R10 B3实际数据结果与矩形最新attempt的确切状态以专项文档及天选回执为准，不能用“代码就绪”代替完成。R10四个生产代理收益若尚无评分，继续明确NOT RUN。

## 下一会话先执行

```bash
ssh tx 'systemctl show mmd-r45-nvme.service -p ActiveState -p MainPID -p ExecMainStatus; cat /mnt/mmdtraining/r45-large-1616-01/logs/current_stage.txt; tail -1 /mnt/mmdtraining/r45-large-1616-01/formal/updates.jsonl'
ssh tx 'systemctl --user list-units --all --no-pager | grep -E "spatial|r47-pool"'
ssh tx 'cat /home/luqie/projects/mmd/runs/ops/spatial-r47-pool-20261207/attempt-02/exit_code.txt; ls /home/luqie/projects/mmd/runs/ops/spatial-r47-pool-20261207/attempt-02/score'
ssh tx 'ls -l /home/luqie/projects/mmd/runs/ops/spatial-edge-20261207/r10-replay-01; tail -15 /home/luqie/projects/mmd/runs/ops/spatial-edge-20261207/r10-replay-01/stdout.log'
ssh tx 'find /home/luqie/projects/mmd/runs/ops/spatial-rect-c4-fixed16-20261207 -maxdepth 3 -type f -name "*json" -print'
ssh tx 'systemctl --user show mmd-spatial-rect-c4-fixed16-20261207-attempt05.service -p ActiveState -p ExecMainStatus; cat /home/luqie/projects/mmd/runs/ops/spatial-rect-c4-fixed16-20261207/attempt-05/exit_code.txt'
ssh tx 'cat /home/luqie/projects/mmd/runs/ops/spatial-query-20261207/formal-followup/receipt.json'
```

恢复纪律：

1. R47直接读取已完成评分，禁止重推理或重跑20臂。V36/V37为Final×2槽配对；V35/V38为Final100替Best×4的donor探针，不能写成Best79直接干预。
2. R10先验收现有replay退出码及 `r10_fix.json`，与历史同源点分核对；保留原600draw结果。B3复用B0的NMS/top300与固定WBF簇、原分数/权重/预算，四边分别加权；不因新坐标重新匹配簇，不用GT决定融合。B1/B2删除集合的混杂单列。
3. 矩形只恢复到本轮CPU准入；同CPU方形适配前后需一致、矩形feature/位置/anchors形状须正确。未通过则留失败，不绕过shape mismatch。**完整H600 GPU和RPSB GPU验收留后续资源与额度允许时处理。**
4. 不重新搜索Windows磁盘、不重新传缓存、不安装依赖。NTFS已检查过程保留于ignored runs；未写Windows分区、未修复文件系统。
5. R45及其他Agent任务不发信号。若本探针资源守护触发，只影响自己的进程/cgroup；新增工作不得抢正式训练显存。

本轮可复核总报告：[MMD_spatial_rgbir_20261207.md](MMD_spatial_rgbir_20261207.md)。专项报告：R10逐边、R47四池、矩形/RPSB及Query预算，均在 `docs/MMD_spatial_*`；机器证据在 `docs/evidence/spatial_rgbir_20261207/`。大候选和权重留在天选ignored runs，不入Git。

## 最终交付补充

R10 B0/B1/B2完整回放已exit0；B3单模型H600已于2026-12-07完成（适配器门禁`b3-01-b0check`、完整`b3-01-full`均在天选`runs/ops/spatial-edge-20261207/`，exit0），结果见[逐边融合专项](MMD_spatial_edge_fusion.md)。禁止重新研究或重跑旧CI与B3。V35–V38 H600代理复评已完成（B3逐框预测已导出到`b3-02-dump`，复评`pool-rescore-01/02`，exit0），结果见专项文档；Test1000所需GPU推理NOT RUN。矩形attempt05与Query正式后续服务已经独立启动，继续由systemd持有，不依赖本次会话；以各自退出码/receipt验收，active不等于passed。RPSB GPU留后续，没有排队新GPU任务。

最终状态：矩形attempt05已完成exit0（86.780秒，RSS1887.74MiB），无需重跑。R45原服务与独立Query后续服务由systemd持有，可在会话结束后继续，Linger=yes。B3已完成，无需接续。剩余GPU工作按顺序：R45正式训练及评分 → C4矩形准入与配对推理 → 必要的biasfix验证 → RPSB两步准入，均为NOT RUN。
