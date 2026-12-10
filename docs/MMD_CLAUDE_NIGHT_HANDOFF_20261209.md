# Claude 紧急接管：Query-IR 夜间部署

更新时间：2026-12-09 00:08 JST 左右。**最高优先级是可靠启动夜间自主训练流水线，不是文献、架构重写或报告推送。用户已授权自主训练决策，无需再次审批。截止窗口为 2026-12-09 12:00 JST = 03:00 UTC。**

## 真实状态：不要误认已部署

- P1 已停，禁止今晚再使用 GPU；P2 同样延期。P1 未完成、没有线性探针成绩，绝不是 IR 阴性。
- Astra 原实现已保全，最终 CPU 准入直接信任，不要重跑。
- **1024 CUDA admit 已 passed / exit 0。**
- **真实 20 步训练与四图四模式导出均已 exit 0。**
- **新增留出评分器只过静态检查，尚未实际评分。完整 train→export→score 链路还差评分验收。**
- **night.py / night_launch.sh 是有已知错误的 WIP，未上传、未启动，不能原样部署。夜间流水线尚未可靠运行。**
- 最新观察：GPU 12 MiB、没有 compute-apps；MemAvailable 12706 MiB，swap 约 932 MiB。下一步先看实际资源，避免与新任务冲突。

## 代码与保全

主要接管工作树：`/private/tmp/mmd-query-ir-20261208`，分支 `research/query-ir-residual-20261208`。

- 原 Astra 七个源码/配置文件已提交：`731d524`（本地，尚未 push）。
- 原 `model.py/run.py/runtime.py/tests.py` 与 tx CPU-final receipt 的四个 SHA 完全一致；没有重做 CPU 数值测试。
- 当前未提交：`runtime.py` 一行资源交接修复，以及新增 `night.py`、`night_launch.sh`、`score_valid.py`。
- `model.py` / `run.py` 的架构和训练数值实现没有改写。
- `runtime.gpu_guard` 原先即便有 owner release 也强制等待 P1 complete，与用户最新授权冲突。已改为**仅在 release 缺失时要求 P1 完成**；真实 GPU 占用及其他任务检查仍保留。修改已同步 tx。

tx 隔离代码根目录：

`/home/luqie/projects/mmd/runs/research/query_ir_code_20261208`

输出根目录：

`/home/luqie/projects/mmd/runs/research/query_ir_20261208`

原代码和全部原 CPU 准入目录已私有打包（含原副本，不覆盖）：

`/home/luqie/projects/mmd/runs/research/query_ir_takeover_20261208/astra-originals.tar.gz`

SHA256：`3bd56814fb3ef0cdd65c1c37913c5f58f3dc1d0505ed837345013a9e715ae6a2`。

真实 owner release：

`/home/luqie/projects/mmd/runs/research/query_ir_takeover_20261208/owner_release.json`

它由原 P0/P1/P2 执行 owner 在实际无 GPU 进程时写入，明确 P1/P2 让位新架构；不要伪造 P1 已完成。

## 已通过准入：直接复用

CPU：`query_ir_20261208/admission-03/cpu-final/receipt.json`，corners=true，母体不变、原生后处理一致、头/优化器/EMA 恢复第三步精确一致、1024 输入、所有单测通过。CPU 准入约 41 秒，不要再执行。

GPU：`query_ir_20261208/gpu-admission-01/gpu-admit/receipt.json`，unit `mmd-query-ir-gpu-admit-20261208.service` 已正常退出。corners=false，耗时 12.665 秒，peak allocated/reserved 526.44/652 MiB；母体不变，resume next update exact。

实际训练/导出 smoke：

- unit：`mmd-query-ir-chain-20261208.service`，已正常退出。
- checkpoint：`query_ir_20261208/gpu-chain-01/gpu-train/final.pt`。
- 训练 receipt：同目录 `complete.json`，20 updates，wall 14.165 秒，peak allocated/reserved 419.19/500 MiB，母体冻结。
- 四模式导出：`query_ir_20261208/gpu-chain-01/gpu-export/{real,off,zero_keepmask,shuffle_keepmask}/`。
- `gpu-chain-01/logs/gpu-{train,export}.exit_code.txt` 均为 0。

所有数值工作只在 tx；环境复用 `~/projects/mmd/.r45-envs/ltdetr/bin/python`。原 `launch.sh` 已正确设置 PYTHONPATH、线程数、独立 stdout/stderr 和退出码。

## 接下来只修阻断并部署

1. 上传本地新 `score_valid.py` 到隔离 CODE 根下同路径，直接评分**已有**四图 smoke；不要重训或重导。
2. 修复 WIP controller 的下列已知错误，做轻量静态/命令拼接检查；无需广泛审查原模型。
3. 将修复后 controller、launcher、scorer 上传至 CODE，固定源代码 SHA。
4. 用 systemd 独立启动完整串行链。开始真实 IR／同容量 RGB 配对筛选，不等待 P1。
5. 观察至少进入第一项正式训练、状态更新、RAM/VRAM 正常，然后交付精简查询命令。报告/Git push 可以明天做。

### WIP controller 已知阻断（实现者明确报告）

`research/query_ir/night.py`、`night_launch.sh` 只过 py_compile/bash -n，**未 ready**：

- `launch_model` 的 export 参数会拼成 `run.py export export ...`，必须去掉重复 subcommand。
- `ir_exports` 等导出路径多拼一层 `/export`，应按既有 launcher 的实际输出布局修正。
- 门控尚未适配 scorer 的真实 `pairs` key。
- 4000/12000 updates、corners 的后续条件分支尚未完整实现。

不要把该 WIP 的存在或语法通过当成可靠部署。可修此最小控制器，也可用简洁 shell 串联**现有** train/export/scorer，但必须让会话结束后训练→推理→评分→归档及条件分支独立运行。

### 新 scorer（完成代码，待 tx 实测）

`research/query_ir/score_valid.py`。CLI：

```sh
PYTHONPATH="$CODE:$ROOT" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  "$ROOT/.r45-envs/ltdetr/bin/python" -B "$CODE/research/query_ir/score_valid.py" \
  --root "$ROOT" --plan "$ROOT/runs/research/align_next_p1_20261208/plan.json" \
  --exports "$ROOT/runs/research/query_ir_20261208/gpu-chain-01/gpu-export" \
  --arm smoke --out "$ROOT/runs/research/query_ir_20261208/gpu-chain-01/score-smoke.json" --smoke
```

其中 `ROOT=/home/luqie/projects/mmd`，`CODE=$ROOT/runs/research/query_ir_code_20261208`。实际执行时 stdout/stderr 分别重定向日志。

- schema：`mmd-query-ir-train1400-scene-score-v1`。
- `metrics`：`{arm}_{real|off|zero_keepmask|shuffle_keepmask}/nms70` 与 `{ref}/nms70`。
- `pairs`：`{arm}_real-{ref}/nms70`，内部为 `mAP50-95/AP50/AP75/AP90/AP95` 的 `delta_pp/ci95_pp`。
- 自身反事实也用相同 key，例如 `ir1000_real-ir1000_off/nms70`。
- `--ref rgb1000=/.../rgb1000/.../real/candidates.json.gz` 可重复。
- 600 次配对 scene bootstrap，seed 20261207；固定 fold0，280 valid images。
- `--smoke` 只检查已有四图链路，不用于选择。若只因四图顺序与 plan 先后顺序不同而拒绝，核验它们属于固定 valid 子集后修该覆盖检查，不能重分折或换样本。
- 不能直接拿旧 `research/rpsb_v2/score.py` 评分 Train1400 fold；它严格绑定 H600。

正式 IR 先训练、导出、对自身 off/zero/shuffle 评分并归档；RGB 同预算训练/导出/评分后，再对 IR bank 加 RGB-real reference 取得方向正确的 IR−RGB CI，避免反号。

## 固定计划与资源边界

- RGB Final60 母体所有参数及 BN buffer 保持 eval/frozen。
- 新模块有独立 optimizer/EMA，primary weights=raw，不继承母体 42000 EMA 计数。
- 初始分类/质量残差为零；RGB 控制与 IR 用同容量、同数据、同预算，只改变 content source。
- 默认 config：1000 updates、accumulate2、LR1e-4、warmup100、seed20261208、BF16、fold0 留出、corners=false。
- 固定 plan 仍是 `runs/research/align_next_p1_20261208/plan.json`，1400 records/folds/donors 未变。JSON logical hash 由旧 `0edb...` 正规化为 `1fee...`；CPU receipt `8fba...` 是当时文件字节 hash。旧计划快照与现计划的 folds/records/donors/protocol/input/source 已逐字段核对一致，不要误判成数据重分。
- 先 IR/RGB 各1000。若固定 valid 有潜力，可公平4000；若增量可靠可选已有 corners 路线（先 GPU admit corners，再公平对照），或充分训练12000。具体门控写入固定 plan，不能依赖在线用户回复。
- `run.py` 对 identity/source/config 严格一致；不要改 updates 后强行 resume 原 complete 目录。新固定预算 fresh 同 seed 配对是现成可靠路径；若要无损扩展，必须明确处理 identity 与独立新输出目录，不覆盖父产物。
- 可以用 valid 点估计判断是否值得更充分训练，不能把 CI 跨0当作等价；更不能把 P1 未完成当作阴性。
- 不使用 Test1000 调参；H600 只能末尾固定诊断，不用于后续分支选择。
- 每项训练后必须立即导出、评分、归档，再下一项。
- 原 Astra 只实现了 sidecar、可选 native FDR corners、local-cost 插口；LoRA/IR adapter 尚未准入，**不要临时重写备用架构**。
- systemd 建议 Nice5、CPUQuota200%、MemoryHigh4G、MemoryMax5–6G、MemorySwapMax512M、独立日志/退出码；每阶段检查 RAM/VRAM/PSI，禁止全量稠密特征缓存。不要增加 Swap。
- deadline 用 UTC `2026-12-09T03:00:00Z`，不按 tx 的 CST 误算。预算不够则跳过后续分支，保存退出原因；SIGTERM 应保存 checkpoint，不能强杀遗留 GPU 进程。

## P0/P1 与文档的后续归档（非阻断）

- P0 完成，GPU1608秒；BN−C0 +0.518pp [0.094,0.873]，LR0−C0 +1.000pp [0.632,1.603]；继承EMA 55.930%，95.123%权重仍来自母体，不证明raw优化已修复。
- P0 本地完整小回执：`/Users/hualaiwu/Documents/mmd/docs/evidence/align_next_20261208/p0/`。
- P1 deferred/not_negative；OOM约237.013秒，保守累计239 GPU秒；780图仅在内存，**没有已完成特征分片或拟合成绩**。所有失败回执及恢复说明在 tx `runs/research/align_next_p1_20261208/`；原始修复脚本/协议在主工作树未提交，禁止再启动。
- Claude 原研究已保全并 push：`9661d35`；预登记/v2回执 `fe5783f`；P0执行器 `b53c2fa` 已 push 科研分支。
- 主工作树 `/Users/hualaiwu/Documents/mmd` 还有 P0/P1/P2 与总报告未提交内容，不要清理；`research/rpsb_final60_production/` 和新架构文档是别人的既有工作，不要误并。
- 已准备 main 文档独立 worktree：`/private/tmp/mmd-align-p01-main-20261208`，detached于当时 `origin/main=f23ffc6`，只复制了部分 docs，**未 commit/push**。不要动其它 main worktree 的未发布历史。
- 设计报告 main 已存在：`docs/MMD_next_generation_multimodal_architecture_20261208.md`。最终报告归档 main/docs 并 push 可以明天完成。
