# R18 最终独立审查阻断：增量修复交付

2026-11-29。仅修复独立审查的三项已确认工程问题；原NO-GO独立报告保留。本报告是实施与定向验证回执，等待独立复核及用户批准。**未生成true批准，未注册任务，未执行R18 CUDA。**

## 1. 根因与修复

| 问题 | 根因 | 修复位置与行为 |
|---|---|---|
| P1 阶段七位小数时间 | live已兼容，stages仍直接fromisoformat | `r18_handoff.py::parse_utc/live_gate/stages_check`统一显式UTC格式及小数精度处理；原文件不改，倒置时间仍拒绝。 |
| P2 显存范围 | 只记录训练free，缺验证/导出free | `r18_cascade.py::start_cuda_memory/sample_cuda_memory/export/fit/smoke_memory/admit`记录训练1/2、H600验证、独立24图导出四阶段，分别reset allocator peak；训练维持20图采样并加首尾，验证/导出逐图和首尾采样。全阶段free及allocator headroom均≥768MiB；缺失/错配/非有限记录拒绝。 |
| P2 C2误触发 | 外层catch接受控制异常 | `run_mmd_r18_windows.ps1::Stage/RequireCascadeFallback`清除旧失败上下文，只接受本次实际子进程退出1＋完整清理＋绑定的类型化失败报告，随后重查当前批准/进程/GPU/资源。`r18_cascade.py::CascadeAdmissionError/failure_record/main`保留原异常traceback，另写阶段/模式/源码SHA绑定报告；明确数值或显存门失败、Torch OOM、缺依赖/未实现算子允许考虑，未知异常不允许。 |

不按错误文本模糊匹配。通用评分失败、磁盘IO、checkpoint身份变化、普通未知RuntimeError/ValueError、停止、查询和清理异常均不自动切换C2。上游验收/互斥/资源交接位于Cascade尝试之前，继续Fail Fast。C2 Final100/1024/EMA CPU迁移/评分灰区/独立授权/两轮CUDA Smoke门均保持原代码和阈值，无C2-B。

## 2. 已执行的最小验证

### Windows实际目标Python3.10

运行`run_mmd_r18_cpu_windows.ps1 -Mode Review -Attempt review-fixes-01`，**退出0**。

- 实际解释器：`.r18-envs/cascade/Scripts/python.exe`，**Python3.10.20**。
- CUDA隐藏，线程1、BelowNormal；`cuda_initialized:false`、`cuda_admitted:false`。
- `tests/test_r18_review_fixes.py` **8项通过**：真实RF时间戳经过完整stages路径、UTC/倒置时间、显存采样聚合、四阶段门及768边界、任一阶段不足、缺失/非有限/错配拒绝、类型化失败分类及实际CLI错误报告路径。
- `r18_review_check.py::actual_rf_stages`直接校验Windows上午RF封存原件的 **11个真实阶段**；45项阶段文件前后hash一致。真实StartedUtc/EndedUtc逐阶段原值留在report。旧`evidence\\stages.json`快照严格重建通过。
- 未读取checkpoint/权重、未加载检测器、未重新评分、未重复8400步日程。

原始证据：`runs/ops/r18-preparation/review-fixes-01/{review.json,exit_code.txt,logs/process.json,logs/stdout.log,logs/stderr.log}`。

### Windows控制接续回归

`tests/test_r18_fallback_windows.ps1`隔离执行生产launcher的`Stage`和`RequireCascadeFallback`函数，以CPU注入进程结果，**20场景全部通过，退出0**。

允许场景：已记录、SHA绑定的类型化Cascade显存准入失败，可进入C2冻结评分门。

拒绝场景：启动前授权、授权撤销、启动前查询、失败后查询、GPU未释放、残留GPU、残留进程、lease状态异常、资源交接失败、停止、cleanup失败、cleanup查询失败、超时、启动器未知异常、缺失败报告、未知runtime失败、runtime身份不符、未知退出码、统一评分失败。

这是真实Windows PowerShell上执行生产控制函数的故障注入，不是真实CUDA失败，也没有创建计划任务或true批准。

证据：`runs/ops/r18-preparation/review-fallback-01/{exit_code.txt,stdout.log,stderr.log,cases/result.json,cases/*/logs/}`。

Mac同8项定向回归通过；后续不扩大测试范围。

## 3. 冻结契约与部署身份

配置逐字节保持原48轮版本，SHA256：

`dd3647063adbc88a9721b54c02ff58be2cd0dd81db46a533c9fb8378b8b0b312`

| 执行文件 | 修复后SHA256 |
|---|---|
| `r18_cascade.py` | `c3e663eddc54a95c0729f5209a427e41a00755809f7e4bbbce164c441c4c91e9` |
| `r18_handoff.py` | `7b279fdf8e68a130dc181cce556e010cd1064eb40dfba9e822c7f2b8cd4e6e5e` |
| `run_mmd_r18_windows.ps1` | `65da5a8ef7078974c0225fe0d77a0ceee4b4edf3f282a0a96f6885d10023fe77` |

48/8400、175warmup、5600/7700衰减、12/24/36/48归档、典型1820×1024、b1a8、AMP、两轮Smoke、COCO正式重新初始化、V09三项固定对照、C2门、WDDM白名单及R15依赖均保持原契约。GPU互斥、Job Object、SSH断线继续运行、防休眠、无健康训练墙钟截止保留。

部署与完整files指纹在Windows实际运行目录生成：

- `runs/ops/r18-preparation/review-delivery/deployment-verification.json`（最新根目录副本同内容）。
- `runs/ops/r18-preparation/approval-template-48-reviewed.json`：**approved=false，operations=[]，allow_known_archive_recovery=false**。
- `runs/ops/r18-preparation/review-delivery/approval-verification.json`：新模板与实际fingerprint一致、旧48模板失配、未批准check拒绝、文件集合规范JSON摘要。
- `runs/ops/r18-preparation/review-delivery/manifest.json`与`evidence.zip`：本次小证据包，不含模型、数据或环境。

旧源文件和旧部署/manifest归档到`review-fixes-before/`；旧批准模板原路径不覆盖。Mac旧`runs/ops/r18-preparation/windows-evidence/`不覆盖，新包在`runs/ops/r18-review-fixes/windows-evidence/`。

## 4. 待用户明确批准的字段

复核通过后，如用户选择完整主线及条件备选，授权边界为：

- `upstream_job`: `20261129-003315`
- `profile`: `b1a8`
- `operations`: `cascade_smoke`, `cascade_train`, `c2_smoke`, `c2_train`
- `allow_known_archive_recovery`: 用户明确授权后可设true；仅允许全部资产通过后对精确旧索引/快照问题独立新建验收报告，不改上游证据。
- `approved_by_user`及`approved`由后续明确授权产生；本轮仅false模板。

四项操作不意味着两路线都运行：Cascade通过时只走主线；只有允许的工程/准入失败且所有C2冻结门通过才考虑备选。Register不带定时触发器，后续获批注册后需启动等待任务，或直接使用Mode Start。Windows用户须保持登录。

## 5. 剩余风险与结论

剩余真实CUDA风险包括Windows/Blackwell算子、正式尺度AMP数值、实际显存与速度、恢复后整轮训练及导出评分；都由原定两轮Smoke验收。显存free是显式采样最低值，allocator峰值由Torch记录，不声称捕获其他进程每个瞬时分配。未知故障选择停止而非猜测fallback。

**三项修复及目标Windows定向验证已完成，具备提交独立复核的注册工程条件。** 当前仍未授权CUDA，未注册或启动R18 GPU任务；最终GO仅能表示允许用户批准并注册条件式接续，不能表示真实CUDA已准入。
