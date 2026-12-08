# R47 / RPSB / Depth CPU systemd 任务交付

2026-12-06。任务由天选用户级 systemd 持有，当前有效 attempt 为 `r47-prep-04`，服务为 `mmd-r47-prep-04.service`。启动前核验18份源码及协议SHA，R45仍在训练，主进程PID9337、nice0、可用CPU0–15；未更改R45环境、进程、亲和性、训练配方或后续导出评分脚本。Mac只开发、控制和分析，所有模型/数据计算在天选CPU。

## 有限任务链

固定26个串行阶段：Final100固定八图actual/off8/off16/off32/biasfix，各臂推理后立即评分；Best79固定八图actual/biasfix，同样逐臂评分；RPSB-minimal CPU前后向准入；Depth/几何小样本调查；条件执行Final100完整H600同CPUactual及四项干预，各臂完成、评分、记录、汇总后才进入下一臂。未排程Best79完整H600或任何训练/GPU任务。

每次推理均严格核验既有EMA检查点SHA；所有干预仅在进程内作用，不写回生产检查点或冻结模型源码。历史actual/zero/prev候选直接复用。RGB特征缓存置于系统盘，按母体/后端/线程族/输入与配置身份隔离，并核查剩余空间。完整H600首次运行前及各后续阶段均根据本轮实测吞吐重估剩余预算；预算不足即停止，而不是盲跑所有组合。

## 无人值守资源保护

- 起始taskset为CPU6/7、nice19、ionice idle，数值库及PyTorch线程受限；systemd CPU上限400%、MemoryHigh4GiB、MemoryMax5GiB。
- 至少8次R45实测更新不高于固定启动基线102%，备用CPU10/11空闲比例大于80%、load小于4、可用内存大于7GiB时，才允许后续阶段扩至4核。同组H600推理锁定数值线程数，避免用线程变化混淆微小消融差异。
- 可用内存低于3.5GiB、R45更新超过180秒未刷新，或至少5次新更新的近8次中位耗时高于固定基线105%，暂停当前新增工作进程组；连续6次健康采样且可用内存大于5GiB、耗时回到103%以内后可恢复。持续压力15分钟则停止。
- R45离开`train`或原服务不再active，立即停止新增任务；只向本任务进程组发送信号，不操作R45。监测间隔10秒。R45原定导出/推理/评分链保持原样。
- 新增工作RSS大于5GiB、阶段预算或整链10小时预算用尽时退出并留档。推理入口另有3GiB可用内存、4GiB自身RSS和125%更新耗时的独立保底守护。

用户级systemd已启用`Linger=yes`，SSH断开不终止任务。服务`Restart=no`，错误不会无界重试；本轮没有配置开机自动重跑或自动训练。

## 持久证据与查看方式

天选根目录：`/home/luqie/projects/mmd/runs/ops/r47-prep-04/`。

| 内容 | 相对路径 |
|---|---|
| 固定计划、启动前身份 | `plan.json`、`predeploy.json`、`baseline.json` |
| 每阶段源码快照与SHA | `source/`、`source-sha256.json`、各阶段`launch.json` |
| 当前阶段、完成记录 | `current_stage.json`、`progress.json` |
| 每臂stdout/stderr/退出码 | `<stage>/stdout.log`、`stderr.log`、`exit_code.txt` |
| 模型、评分、Depth、RPSB结果 | `<stage>/results/` |
| 资源、预算估算 | `resources.jsonl`、`h600-budget-estimate.json` |
| 每阶段更新的R47指标及高IoU留存 | `r47-summary.json`、`r47-summary.md` |
| 完成或停止原因 | `complete.json`或`stopped.json`、`exit_code.txt` |
| systemd实际终止原因 | `service-exit.json` |

```bash
ssh tx 'systemctl --user show mmd-r47-prep-04.service -p ActiveState -p SubState -p ExecMainStatus'
ssh tx 'cat /home/luqie/projects/mmd/runs/ops/r47-prep-04/current_stage.json'
ssh tx 'cat /home/luqie/projects/mmd/runs/ops/r47-prep-04/r47-summary.md'
```

完整H600尚未结束时，不把增量汇总中的空缺视为零收益或完成。CPU/GPU历史候选存在已知数值差异，小CPU消融收益仍需后续同GPU后端复核；本链不启动该GPU复核。RPSB仅作候选架构与梯度准入，8GB显存及比赛预训练资格分别保留待确认。

## 失败现场

attempt01在模型构造前记录dtype时引用未定义的`model`，stage退出1、调度器与systemd退出75，未进入模型或RPSB计算。源码已修正为构造前记录预期dtype、构造后读取真实dtype；attempt02使用新输出目录及完整源码校验。attempt01原件保留在天选`runs/ops/r47-prep-01/`及Mac`runs/research/r47/failed-attempt-01/`。第一次文件清单校验还发现未上传的旧R46 `launch.sh`；它不在执行链中，已补齐，attempt02的18份文件全部校验通过。

启动保护与有限预算的6项标准库检查在天选通过，原日志及exit0留在attempt01的`guard-check/`。它们验证资源决策与吞吐预算分支，不等于已经实测触发过暂停/恢复或签收GPU数值一致。

attempt02完成Final100八图actual推理：65.765秒，峰值RSS1465952KiB，CUDA未初始化；完整原生模型、缓存特征路径及诊断插桩的首图输出差均为0。随后的评分因`inputs_path`初始化缩进错误退出，整链停止。评分修正后由`mmd-r47-score-debug-01.service`只读复用该候选，13.32秒完成评分、exit0、峰值RSS421232KiB、未导入torch。attempt03逐文件SHA验证后复用这两份已完成阶段，并复用原特征缓存，不重复该推理或评分；每个复用阶段都有`reuse.json`记录来源及逐文件哈希。Final100八图系列固定2个数值线程，后续H600系列再根据当时资源观测锁定线程族。

首次actual短窗口跨越R45第4025步保存边界，两次更新中位数41.843秒不能当作稳态吞吐；原稳态基线30.074秒。资源记录保留该间隔，不把它未经控制地归因为CPU竞争，也不据此宣称全程零影响。后续扩核仍需至少8次稳态实测满足条件。

最终启动验收：attempt03在RPSB小图位置编码缓存处退出75，后续阶段未启动，失败即停机制正常。仅对探针启用动态位置编码/anchor并使用128输入后，attempt04逐文件SHA复用14个已成功R47阶段；RPSB与Depth均exit0，16/26阶段完成，当前H600 actual运行。实测只有一个调度器和一个工作进程，attempt01/02/03均无MainPID，Linger=yes，CPU/内存/优先级与KillMode/Restart均已核验。验收原件为`runs/ops/r47-prep-04/launch-acceptance.json`。未人为触发真实内存压力暂停/恢复，也未主动注销用户；退出会话后不再陪跑。
