# R38 C3-X：正式 GPU 准入与训练执行

**2026-12-04完成更新：** 原attempt完整100轮、Final100 EMA、H600原生导出及既定统一评分全部exit0；100轮/8800边界、实际optimizer及EMA更新8790、原生AMP跳步10。完整权重/候选SHA、逐轮健康与阶段退出核验见[R38×Round8统一分析及生产冻结报告](MMD_R38_Round8_production_decision.md)。该后续CPU任务已冻结V24～V27，Test1000等待授权。下文保留原准入及启动时记录。

2026-12-03。用户已明确授权 R38，R34 已结案。当前生产冠军 **V20，线上 59.6%**；本轮研究评价仍固定 **V16，H600 59.432479%**。本文件记录实际运行，最终训练结果以 Final100 后的原生导出和统一评分报告为准。

## 配置及部署身份

- 本地 `main`、`origin/main` 和 `git ls-remote origin refs/heads/main` 均为 `07c976d8f95002526dc60a3632aa2841e22f88d8`。`upstream` 保持官方 `Hongyao-Chen/MMD_baseline`。
- Windows 执行根为 `C:/Users/96451/projects/mmd`。其 `.git/refs/heads/main` 为历史部署值 `2083d5b92b1c7edcd2a7e19880832fbc9caa95e1`，未把该指针冒称当前部署身份。实际逐文件 SHA 核验：19 项已有 R28/R15/数据/评分依赖与本地主线一致；缺少的 R38 专属文件及固定 V16 spec 按清单新增部署。
- 本地已有 R40/R41 未提交报告、证据和研究代码保留。Windows 首次部署拒绝覆盖任何已有目标；后续仅对本轮新增文件进行预期 SHA 检查后的修订，旧版本及失败 attempt 保留。
- 天选：RTX 5050 Laptop，8151 MiB，驱动 621.14。启动前显存 390 MiB、GPU 0%，无 Python 进程、无 Running/Queued MMD 任务、无 R38 目录或任务。

冻结配方：DEIMv2-X / DINOv3-X，公开 COCO 初始化，RGB1024 / ImageNet，Train1400，100 epochs，b2/a8，有效 batch16，workers2，seed0，原生 AMP；每轮 1050 全图槽位 + 350 固定 .625 四角裁片槽位，700 microbatch / 88 累积边界。AdamW、全局 LR .00025、DINO LR .000005、warmup2100、flat50、noaug92、matcher83、EMA .99995/2000 均沿既定实现。固定主交付 Final100 EMA。

| 资产 | SHA256 |
|---|---|
| `mmd_r38_c3.json` | `81bdb734e27b0d1fc7f06f5845496be9d439abb1c3959dbc298299355abac520` |
| `mmd_r28_deimv2_x.json` | `62e5895001626f01ed8453d6d8dd3962f444056635b76b853aaef106d3db015b` |
| 公开 X 初始化 | `c15e1860118e6841f8f803219507dbfb630c2aa0164ab723c339b94e554bae7f` |
| V16 评价 spec | `9a80707eaff8d22007a1c7c0338c7a54c408504f4eabde336ce18b680d0bf986` |

## 准入实施与运行记录

新增 `r38_gpu_admission.py` 仅用于一次性 GPU 准入：真实双空窗、真实密集裁片、原生 matcher/FGL/backward、DN query 及 unscale 后梯度观测。训练用 fresh model，不继承准入更新。原定 epoch index 4/50/92、各 64 microbatch 压力阶段保持。launcher 增加原有进程 helper 的 GPU/进程遥测落盘；训练配方未改。

1. Windows loader-only Prepare **exit0**，覆盖 4/50/92 三阶段，每阶段真实 8 图，其中两个空裁片；未初始化 CUDA。
2. `attempt-20261203T125920273Z-35802c0f`：评分资产预检 **exit1**，发现部署缺少 `docs/evidence/r31_astra/split.json`，未进入 CUDA。补齐已有冻结原件并核对 SHA `b05532eab1779ced64328d93be1d1024fae4b9011a5d1b438b549a51e05d9e5f`。
3. `attempt-20261203T130112016Z-03d276ff`：评分预检 **exit0**；首轮边界准入 **exit1**。双空窗 loss 有限，但观察到的两个空窗累积边界均 AMP overflow，未证明有限梯度更新。密集裁片保留 46/45 GT，DN184；8 边界中成功更新5、跳步3、EMA5，峰值 allocated5697.04 / reserved5996 MiB。该失败保留，未启动正式训练。
4. 为判断原生 GradScaler 的缩放收敛，边界准入延长为 16 个累积边界并记录非有限梯度类型；保留默认初始 scale、原始数据和全部训练参数。该有界复验属于必要准入诊断。
5. **`attempt-20261203T130404552Z-332c15d5`：GPU smoke exit0，正式 epoch1 已启动。** 空窗在原生 scale 回退至1024后连续5个累积边界梯度有限且成功更新；密集裁片成功5次。总计16边界、10次optimizer更新、6次AMP跳步、10次EMA更新，所有loss有限。初次失败为短探针未覆盖空窗缩放收敛；未发现需要修改模型、loss或正式AMP配置的缺陷。

| 准入阶段 | microbatch | 成功更新 / 跳步 / EMA | 最大 DN | allocated / reserved MiB | 秒 |
|---|---:|---:|---:|---:|---:|
| 双空窗 + 46/45 GT密集裁片 | 128 | 10 / 6 / 10 | 184 | 5697.04 / 5996 | 82.00 |
| epoch index4 | 64 | 4 / 4 / 4 | 484 | 6143.34 / 6262 | 57.87 |
| epoch index50 | 64 | 4 / 4 / 4 | 200 | 5734.08 / 6010 | 55.31 |
| epoch index92 | 64 | 5 / 3 / 5 | 200 | 5732.86 / 6002 | 53.62 |

index4观测到Mosaic41、MixUp42、CopyBlend30个样本；index50观测到CopyBlend48；index92三种增强均为0。每阶段128样本中32为裁片，保留全部有效GT及空窗。压力阶段最小CUDA可用显存760MiB，无OOM。三个阶段使用独立fresh model，故各自均会经历默认GradScaler启动校准。

正式任务 **`MMD-R38-C3-X`**，attempt **`attempt-20261203T130404552Z-332c15d5`**。Task Scheduler持有隐藏pwsh进程，`InteractiveToken`、无trigger、IgnoreNew、54h时限；已在启动SSH退出后另建SSH连接核验仍为Running。Windows用户须保持登录，普通SSH断线不影响任务。

实际生产源码SHA绑定于 `cpu/ready.json`、`smoke.json`、`train/provenance.json`及每个完整checkpoint；新增准入脚本最终SHA为 `511876354c25fad7e34a8381afb0ecd4f58cef6e0309956ce806181ce6f4ba05`，`r38_train.py`为 `52826dba0e8c8bd0acabe7036992e665f27cbe4759e20fd749cc14622d6c1273`，launcher为 `291058591073df8c40da6a2f14ca6e941124a325b91ac1395f25763b04c9fc88`。工作区修订尚未提交。

准入阶段53.62～57.87秒/64 microbatch，线性折算约9.8～10.6分钟/700 microbatch，100轮约16.3～17.6小时，尚不含完整epoch的数据启动、checkpoint保存及最终评价开销。完整epoch实测优先于该初估。

### 完整首轮与跨进程恢复

**UTC 13:18:19 已验证 epoch1 完成并由新 epoch2 进程恢复。** 首轮实际 **567.719秒（9.462分钟）**，700 microbatch、1400样本（1050全图+350裁片）、88边界，成功optimizer82、AMP跳步6、EMA82；平均loss **72.916407**，peak reserved **6018MiB**，`last_iter=699`。首轮线性100轮为15.77h；结合增强压力阶段及持久化开销，完整训练估计 **16～18h**，最终导出评分另计，预计北京时间12月4日上午完成。

首轮 `last.pth` SHA为 **`83453b08856c7bc283ae9af1b3ca42a83de9e58bb8b79e75fe8e93c1a938d8f2`**（该路径后续会原子更新）。新进程恢复回执核对：epoch1、EMA82、Adam82、scheduler699、GradScaler1024及growth tracker73，Python/NumPy/torch/CUDA RNG齐全，源/数据/配方身份匹配。恢复后的四组LR为 `5.539693877551021e-7, 5.539693877551021e-7, 2.7698469387755103e-5, 2.7698469387755103e-5`。epoch1计入100轮，epoch2随后完成后按既有计划再次恢复至Final100。

该回执验证完整checkpoint在新进程加载、时钟核对及继续训练入口，不宣称进行过完整X双分支逐位等价训练。

**最终启动核验 UTC 13:19:32（北京时间21:19:32）**：任务Running，epoch1进程exit0且Job Object清理后子进程0；epoch2已实际执行首批 `loss65.6169`，GPU利用率99%，总显存6647MiB。完整 `last.pth` 已存在，819,518,932字节；流水线最终退出码尚未产生。

首批正式日志（UTC 13:09）：`Epoch: [0] [0/700] loss: 64.5521`；第一个batch包含模型/worker启动，其即时ETA不作整轮估计。训练stderr目前仅官方GradScaler弃用提示。

UTC 13:15:55 固定快照已到500/700，最近窗口约0.77～0.80秒/microbatch，GPU总占用6547MiB；正式训练截至该快照peak allocated5717MiB。首批日志摘录：

```text
Epoch: [0] [100/700] eta: 0:09:09 loss: 73.3784 (73.2298)
Epoch: [0] [200/700] eta: 0:07:10 loss: 72.5391 (73.5547)
Epoch: [0] [300/700] eta: 0:05:35 loss: 72.3275 (73.7133)
Epoch: [0] [400/700] eta: 0:04:07 loss: 69.3606 (73.5395)
Epoch: [0] [500/700] eta: 0:02:43 loss: 69.1441 (73.2930)
```

小型准入回执：[gpu_launch.json](evidence/r38/gpu_launch.json)。完整原件及日志保留在Windows运行目录，本地签收在已忽略的 `runs/ops/r38-execution/`。配方/launcher合同单测通过，Python AST、源码SHA和`git diff --check`通过；真实CUDA准入是主要运行验证。首次单测命令误用了不存在的类名，未执行测试；改用实际`Admission`类后通过。

### 路径

以下均相对 `C:/Users/96451/projects/mmd/runs/ops/r38-c3/`：

- `attempts/attempt-20261203T130404552Z-332c15d5/request.json`：授权及评分资产身份。
- `attempts/<attempt>/{scoring-check,smoke,epoch1,epoch2,fit,export,score}/{stdout,stderr}.log`：分离日志。
- `attempts/<attempt>/<stage>/telemetry.jsonl`：GPU显存、利用率、温度、功率、时钟及launcher直接子进程工作集（不等同整个训练进程树RSS）；`process.json`：退出码及Job Object清理。
- `attempts/<attempt>/exit_code.txt`：整条流水线最终退出码；运行中尚不存在。
- `train/last.pth`：每个完整epoch原子提交的完整恢复状态。
- `train/final100-ema.pth`：训练完成后固定主权重。
- `train/epoch-NNN.json`：逐轮loss、用时、LR、显存及四类计数。
- `endpoint/{candidates.json.gz,report.json}`：Final100 H600原生候选及身份。
- `evaluations/<attempt>/report.json`：完整统一单模及固定融合评分。

## 训练后固定评价

计划任务原有串行链为：评分资产校验 → GPU smoke → 完整 epoch1 → 新进程恢复 epoch2 → 恢复 fit 至100 → H600 FP32 原生全图导出 → 统一单模及 V16 add4 评分。`pipeline-complete.json` 仅在导出与评分报告均存在时写入。

评价记录单模 raw/NMS70，AP50–95、AP50/75/90/95、逐类 IoU 表、中小目标高 IoU 覆盖、新增覆盖与实际融合留存、固定 add4 边际。评价输出为 `runs/ops/r38-c3/evaluations/<attempt>/report.json`；原生候选位于 `endpoint/`。

R28 Final100 同口径参考（复用已冻结统一评分）：

| 单模 | mAP50–95 % | AP50 % | AP75 % | AP90 % | AP95 % |
|---|---:|---:|---:|---:|---:|
| R28 Final100 raw | 54.390363 | 80.826011 | 56.047624 | 25.758516 | 7.608775 |
| R28 Final100 NMS70 | 54.378229 | 80.952093 | 55.971585 | 25.676602 | 7.607108 |

V20 的含 Full 训练内 H600 分数不作为此任务泛化准入标准。固定 Final100，不按 H600 选 checkpoint；无权重搜索、Test1000 调参或提交生成。

## 状态与恢复命令

在 Mac 执行（Windows SSH 当前默认 shell 为 PowerShell，直接调用 `pwsh`）：

```sh
ssh -n tianxuan 'pwsh -NoProfile -NonInteractive -File C:/Users/96451/projects/mmd/run_mmd_r38_windows.ps1 -Mode Status'
ssh -n tianxuan 'pwsh -NoProfile -NonInteractive -File C:/Users/96451/projects/mmd/run_mmd_r38_windows.ps1 -Mode Stop'
# 确认原 attempt 已结束且有完整 last.pth，再显式恢复：
ssh -n tianxuan 'pwsh -NoProfile -NonInteractive -File C:/Users/96451/projects/mmd/run_mmd_r38_windows.ps1 -Mode Start -Resume -GpuAuthorized -R34EntireProductionCompleted'
```

`Stop` 请求在完整 epoch checkpoint 后暂停。`Resume` 使用完整模型、EMA、AdamW、GradScaler、LR 和 RNG 状态。首次 epoch 提交前失败则先保留故障 train 目录，再按实际根因处理，不能将不完整状态冒充可恢复 checkpoint。
