# R33 / C1-X 工程接管

接管日期：2026-12-02。原工作树 `/Users/hualaiwu/Documents/mmd`，`main`，接管 HEAD `43db8e0`。只有这一处 Git worktree；保留 Astra 的全部未提交文件和现有文档差异，没有 reset、stash、提交或推送。`origin` 为个人仓库，`upstream` 保持 `Hongyao-Chen/MMD_baseline`。

## 接管范围与决策来源

已阅读 R30 报告（含最终有效附录 A）、`research/r30/next_stage_plan.json`、R31/R32 结案报告、R33 配方/训练/导出/评分/启动器，以及 Astra 未提交的 `r34_x_full.py`、`run_mmd_r34_windows.ps1`。R30 索引是历史决策，不覆盖当前用户授权。保留已有实现，不重新做文献研究或旧实验。

C1-X 继承 Astra 草稿：原始授权 COCO X 初始化，Train2000 自然 100 轮、固定 Final100 EMA，RGB1024、b2/a8、worker2、seed0、AMP；每轮 1000 microbatch / 125 边界，共 12500 边界。保留草稿的 `aug_end_exclusive=99`、原 matcher/optimizer/EMA 与学习率策略；没有替换成 8800 更新政策，没有改变模型或融合权重。训练无验证 loader/evaluator，不做 H600 Best、早停或选参。

## R33 保护与新增授权

原任务：`attempt-20261202T102144613Z-a363f687`；调度任务 `MMD-R33-Best93-<attempt>`。接管时只读观察为 `Running / fit`，已保存 epoch95：原生 AP 55.687827%、AP75 58.416649%。epoch94 分别为 55.542201%、57.430287%。两轮回升不能直接确定继续训练价值，也不能与比赛转换评分混用。

用户随后将 100 轮改为第一阶段观察终点：先完整完成现有任务；根据完整趋势、H600 单模和固定 V16 融合边际贡献决定是否追加 5～10 轮；有证据才进一步延长，平台/持续下降及时停止。后续若延长，必须独立记录恢复点、学习率/增强调度和终点，不机械越过当前 tail scheduler 的定义域。

当前训练源码、配方、任务和日志不改。已另存 epoch95 完整状态；`r33_preserve_windows.ps1` 的独立文件归档任务继续保留本观察窗口后续完整状态（包括 EMA/optimizer/RNG），不控制训练，不初始化 CUDA。它使用允许源文件被原子替换的文件共享方式，所有副本及 SHA 记录写入 `runs/ops/r33-best93/archive-observed/`。epoch94 在接管前已被覆盖，未声称恢复该权重。归档任务名 `R33-Preserve-FirstWindow`，不占 GPU，也不阻断原任务后续的 GPU 互斥检查。

## C1-X 实现

- `r34_x_full.py`：复用 Astra 全量标注合并、原权重迁移、训练、完整状态恢复、固定终点导出。补充 CPU 小尺寸更新和 optimizer/EMA/scheduler 保存恢复，以及 1000 microbatch 新时钟检查。记录真实 CPU 首次失败并修正 PyTorch 2.7 AdamW 内部 defaults 参数不能直接传回构造器的问题；不改变优化器超参数。
- `run_mmd_r34_windows.ps1`：保留独立 GPU smoke→fit 调度、互斥、拒绝占用、50h 上限、epoch 边界暂停/显式恢复。Prepare 改为启动独立 CPU 调度任务，SSH 返回后仍运行。
- `run_mmd_r34_stage_windows.ps1`：独立调度 prepare（训练准入→评分资产准入）、collect、score；分别写 stdout/stderr、进程清理记录、退出码。collect 要求显式 GPU 标志，并在已有 MMD/GPU/Python 工作负载时拒绝启动。没有自动排队、自动重试或自动训练。
- `r34_export.py`：只读取固定 Final100 EMA，原 RGB1024 FP32 官方 H600 loader/postprocessor，原生 query×class top300、阈值0、裁边归一化、无 NMS。候选及报告原子发布，绑定 checkpoint、complete、配方、源码身份和候选 SHA。
- `r34_evaluate.py`：固定 V16 第一18流，只替换最后 X×4；类内 NMS .70 一次、WBF .75 avg、原 R6/R7 witnesses 和 R31 OOF heads/cutoff/cap 不变。逐图精确重放原 V16 后评分；不重新拟合、不搜索权重、不计算 CI。全量训练已含 H600，因此所有 R34 分数仅为训练内诊断，`training_overlap=true`、`independent_generalization=false`。

运行产物在已忽略的 `runs/`、权重在已忽略的 `weights/`，无新增需入库的数据/模型/环境。没有下载、安装或访问 Test1000 调参。

## 串行命令（天选项目根目录，PowerShell 7）

CPU 准入可在 R33 期间执行，实际 GPU 训练必须等当前 R33 全链路及任何获准续训结束、确认空闲后手动执行。

```powershell
Set-Location C:/Users/96451/projects/mmd
# 独立CPU准入，立即返回 attempt 和日志路径
pwsh -NoProfile -File ./run_mmd_r34_windows.ps1 -Mode Prepare
# 将上一步实际 attempt 填入，查看CPU准入退出码
pwsh -NoProfile -File ./run_mmd_r34_stage_windows.ps1 -Mode Status -Attempt <cpu-attempt>

# 仅在R33及其后续任务结束、GPU空闲且决定执行C1时运行
pwsh -NoProfile -File ./run_mmd_r34_windows.ps1 -Mode Start -GpuAuthorized
pwsh -NoProfile -File ./run_mmd_r34_windows.ps1 -Mode Status
# 需要恢复已有C1训练时，显式使用（不自动重试）
# pwsh -NoProfile -File ./run_mmd_r34_windows.ps1 -Mode Start -GpuAuthorized -Resume

# C1完整训练成功后，独立GPU导出（立即返回）
pwsh -NoProfile -File ./run_mmd_r34_stage_windows.ps1 -Mode Start -Stage collect -GpuAuthorized
# collect退出0之后，独立CPU评分（立即返回）
pwsh -NoProfile -File ./run_mmd_r34_stage_windows.ps1 -Mode Start -Stage score
# 按各阶段实际返回的attempt查最终退出码
pwsh -NoProfile -File ./run_mmd_r34_stage_windows.ps1 -Mode Status -Attempt <stage-attempt>
```

任务由 Windows Task Scheduler 持有，子进程在私有 Job Object 内，stdout/stderr 直接写不同文件，不向 SSH 终端转发进度条。日志及最终退出码按 attempt 持久化；SSH/Agent 断开无需重启任务。使用 Interactive principal，需 Windows 用户登录会话仍在；不等同于支持注销/重启后无状态续跑。

训练输出 `runs/ops/r34-x-full/train/last.pth`（完整状态）、`final100-ema.pth`、`complete.json` 与逐轮 telemetry。GPU smoke 保留密集真实样本和强增强准入；本次在 R33 占 GPU 时不执行。导出输出 `endpoint/{candidates.json.gz,report.json}`；评分输出 `evaluations/<score-attempt>/{single_raw,single_nms70,R34}.json.gz` 和 `report.json`。各阶段失败保留原件，评分按 attempt 隔离目录，不覆盖既有成功 endpoint/评分结果。

## 当前准入与待结事项

最终 Windows CPU 准入：`attempt-20261202T111126497Z-5145fef5`，prepare / evaluation-check / 总退出码均为 **0**，两个子进程 `CleanupOk=true`、`TimedOut=false`。本地与 Windows 五个部署文件 SHA 一致，回执绑定最终源码。原件：[最终 CPU 回执目录](evidence/r34/cpu-attempt-20261202T111126497Z-5145fef5/)。

| 准入项 | 实际证据 |
|---|---|
| 权重/源码/配置/数据 | 原 COCO 权重 SHA/长度、R28 有效配置、R11 标注/manifest、冻结 V16 recipe 全部通过固定哈希；2000 RGB 路径齐全，1400+600 标注合并为 14417，annotation ID 唯一 |
| CPU 前向 | 真实 loader `[2,3,1024,1024]`；单图输出 `[1,300,12]` logits 和 `[1,300,4]` boxes；CUDA 未初始化；972 tensors 迁移、17项按既有契约跳过 |
| CPU 状态/新时钟 | tiny `[2,3,128,128]` 一次反向/optimizer step/EMA update，保存及恢复成功；2999/50000/91999/99999 microbatch 学习率有限且为正 |
| 评分资产 | 600图、364场景、5个OOF heads、2 witnesses、固定 V16 reference 的输入/哈希/依赖通过；本准入不计算 AP、不训练 head |
| 依赖 | torch `2.7.1+cu128`、torchvision `0.22.1+cu128`、transformers `4.51.3`；fusion NumPy `1.26.4`、sklearn `1.7.2`、joblib `1.6.0`、ensemble-boxes `1.0.11` |
| 断连/占用 | Prepare 从 SSH 返回后由 Task Scheduler 独立完成；R33 Running 时调用 C1 Start 被拒绝（exit1），建 attempt 之前退出，未创建 C1 GPU task |

保留第一次真实失败（AdamW ctor 内部字段）与修复后的首次成功证据。另一个真实阻塞已修复：评分失败后原固定输出目录会让重试必然失败；现改为 `evaluations/<attempt>`，因此成功/失败评分均独立保留。该修改后刷新了最终 source-bound 准入，并非重复研究/训练。

**未执行**：C1 GPU smoke、完整训练、真实终点候选导出及 AP 评分（权重尚不存在）；CPU 准入不等于 CUDA 数值/显存/恢复或比赛收益验收。C1 没有 GPU attempt、没有自动接续队列。此轮实现 H600 固定配方诊断链路；未生成新的 Test1000 生产包或比赛提交。R33 最终趋势/评分尚待当前原任务结束，不能根据 epoch94/95 两点提前宣告应延训。
