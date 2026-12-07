# Query 候选预算诊断（2026-12-07）

实验 ID：`spatial-query-budget-20261207`。本轮不改 R45 正式导出，不增加 GPU 推理。代码为 `research/spatial_query/diagnose.py` 与 `wait_formal.py`；本地基准 commit 为 `f0cc162ae862d7a52050e74825d1337f2f845e80`，新增源码用 SHA 绑定。天选 Git HEAD 为旧同步基准 `2083d5b`，不能把它当作实际运行源码版本；回执另记源码 SHA。

## 已执行结果

2026-12-07 在天选 Linux 的现有 `.r45-envs/ltdetr` 环境，复用 `runs/ops/r45/large-1024-03/admission/export/` 四图缓存，执行：

```bash
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  timeout 180 taskset -c 6,7 nice -n 19 .r45-envs/ltdetr/bin/python -B \
  research/spatial_query/diagnose.py \
  --candidates runs/ops/r45/large-1024-03/admission/export/candidates.json.gz \
  --output runs/ops/spatial-query-20261207/admission4
```

退出码 **0**，计算耗时 **0.1644 秒**，峰值 RSS **43,056 KiB**。stdout、stderr 和退出码分别在 `runs/ops/spatial-query-20261207/{stdout.log,stderr.log,exit_code.txt}`；机器评分及两个 300 行候选缓存位于 `admission4/`。原候选 SHA 为 `ca0f1604199136aeb8e56b0c2d49488ca1f499d5072730bd245aab9f5dbc3886`。Mac 原件镜像为 `runs/ops/spatial-rgbir-20261207/evidence/r45-admission-query.tar.gz`，诊断回执为同目录 `query-admission4.json`。

增加完整Query合同检查及绝对时间/环境字段后，2026-12-07 04:36:56.804091–04:36:56.943354 UTC用同一四图缓存做了一次独立代码验收，`admission4-receipted/` exit0、内部耗时0.1521秒、RSS43,196KiB，所有AP和覆盖计数与首跑逐项相同。该回执确认检查点只完成4次optimizer更新；仍不作为正式模型证据。新回执已纳入可提交机器摘要的 `receipted_repeat` 字段。

这是历史准入检查点，不是正式 R45 完训模型。四图比赛 top100 mAP50–95 从 **0.34154%** 变为 **0.33057%**；AP90 均为 **0.12694%**。300 行阶段的独立 GT 覆盖在 IoU≥.5 新增1、损失2，IoU≥.75 新增0、损失3；最终 top100 两档各新增0、损失1。IoU≥.9/.95 均无新增或损失。这些数字仅验证代码实际读取缓存并评分，不评价正式 Query 方案价值，也不外推 H600。

## 协议和证据边界

原生导出按 query 顺序遍历 300 个 query，再按类别0–11输出全部分数。仅在每图恰好3600行、每组12行类别顺序正确且几何完全相同时恢复原 query ordinal；若几何过滤造成缺 query，诊断直接报错，绝不伪造原 ID。最终会保存独立 `query_ids.json.gz`。

| 信息 | 实际检查结果 |
|---|---|
| 显式 Query ID 字段 | 没有；六列行只有类别、框和置信度 |
| 可验证的 query 身份 | 当前源码直接遍历原生 boxes/logits 数组；完整300×12时可用数组 ordinal，不能对缺行缓存如此推断 |
| 完整12类分数、top300前候选 | 四图实物每图3600行，已核验；正式600图缓存尚未生成，不能预先宣称齐全 |
| 缺失信息处理 | 缺完整分组、经过截断或无法确认原生顺序则停止诊断，记录限制；独立CPU服务不能补回已经丢弃的信息 |

对照按原分数稳定排序取300行；实验先选每个query最高类别，再按原分数补足预算。当前完整300-query合同下，首轮已经恰好填满300行，不存在剩余补足名额。GT只用于后续评分和覆盖统计，不参与选择。比赛评分器对各300行列表再执行正式 top100；覆盖为独立GT最佳同类IoU，不是一对一召回率，也不是逐行因果归因。强池评分另行进行，单模型覆盖不等于强池净收益。

## 正式模型后续任务

初查时 R45 仍在训练，第5681/6300次更新，最近12次更新约30.1秒。随后从实际 PID9349/9337 的 `/proc/*/cgroup` 核实，当前任务属于系统级 **`mmd-r45-nvme.service`**，入口是 `/etc/mmd-r45-nvme/run.sh`，不是已停用的用户级 `mmd-r45.service`。原链已有训练→Final导出/评分→Best导出/评分安排，本轮没有改变该服务或其源码；最新观察第5698步仍为train。

已启动独立用户服务 `mmd-spatial-query-followup-20261207.service`，启动状态 active、PID56351、ExecMainStatus0。该任务每30秒只读检查原链状态，最多等待10小时；只有原链 `current_stage.txt=completed` 且对应正式评分 `report.json` 退出0后才执行 CPU 诊断。训练/正式评分失败则停止，不阻塞或重启原链。不使用GPU、不安装依赖。CPU6/7、nice19、CPUQuota100%、MemoryHigh1500M、MemoryMax2G、单个诊断最多1200秒、服务总时限39000秒、Restart=no。

正式后续产物在天选 `runs/ops/spatial-query-20261207/formal-followup/`，包含 `receipt.json`、Final/Best各自的日志、退出码、原始/Query优先候选及评分。外层日志为 `followup.stdout.log`、`followup.stderr.log`。**启动成功不等于正式评分或诊断已完成；本报告此时没有正式H600 Query结果。**

```bash
ssh tx 'cat /home/luqie/projects/mmd/runs/ops/spatial-query-20261207/formal-followup/receipt.json'
ssh tx 'systemctl --user show mmd-spatial-query-followup-20261207.service -p ActiveState -p ExecMainStatus'
```
