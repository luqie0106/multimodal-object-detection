# R20结案与V10/V11生产实施准备

2026-11-30。R20研究正式结束。当前正式最佳仍V09 56.6%；目标58.5% / 60% / 65% / 70%。本轮仅Mac本地实施准备：未连接Windows，未启动CUDA，未注册任务，未修改R18，未生成正式提交材料。

## 冻结配方

| 版本 | 新增DEIMv2成员 | H600配方代理 | 配置 |
|---|---|---:|---|
| V10，主候选 | Train1400 Best87 EMA，权重4 | 58.462119% | `mmd_r20_v10.json` |
| V11，第二候选 | Train1400 Final100 EMA，权重4 | 58.233696% | `mmd_r20_v11.json` |

其他全部复用V09原始生产候选，**不以V09最终top100替代原始成员**：十二路YOLO原权重×7/22（总3.5），RTfull2、旧DEIM Native Final2、RF Medium Final4；加DEIMv2 4，总15.5。新成员RGB square1024、FP32、ImageNet归一化、原生flattened query-class top300、导出阈值0、坐标裁剪、无原始NMS；进WBF前类内NMS .70。WBF .75、avg、allows_overflow=False；沿用V09 confidence > float32(.001)、12类、每图top100、TXT格式及坐标契约。不再搜索、选轮、训练或删成员。

| checkpoint | SHA256 | 加载EMA状态指纹 |
|---|---|---|
| Best87 | `9c07f225367b47120a10c93e588d62f496ebe439d42cd519a017e26293c71eb3` | `f15d4e7bccc5dde9ba8241b831c1d634e4b89f91d3f8880506618fcbc4cdbfa5` |
| Final100 | `2a7062702a43803525025bb9ffdc5d9a21b53329ce93fda2f7b49d5f8b6450d4` | `4e30c64bc076b4515eac353d395e69d48cb257e9b467408fc466233ecabe3d86` |

运行目录：`runs/rgbdt/mmd-r15-deimv2-large-1400-20261129-003315-queue/`，V10=`best.pth`，V11=`last.pth`。使用R15的`load_checkpoint`和`configuration`，严格载入`ck['ema']['module']`，逐tensor一致性、QKV mask、epoch和状态指纹验收；不用普通model状态或部署融合权重。配置同时固定R15 H600参考候选SHA、导出报告SHA与推理参数，**H600参考候选身份不等于新Test1000候选SHA**。

## 实现与复用

- 新增 `r20_production.py`：版本配置校验、V09原始候选复用、官方无标签loader适配、逐图缓存导出、融合、ZIP和独立逐行回放。`collect`是唯一CUDA阶段。
- 新增 `run_mmd_r20_production_windows.ps1`：独立计划任务 `MMD-R20-V10-V11`，V10全部成功后执行V11。仅`Start -AuthorizeGPU`才注册启动；不自动等待、接管或修改R18。
- 原V09生产job固定为`runs/val/mmd-r14-v09-jobs/job-20261128-224548/`；复用V09 `sources/rf_cache`、历史代码包身份校验、`postproc_eval`、`make_results_zip`及`verify_package`。新版本不调用旧成员的collect。
- R15原生路径保持：官方`cfg.val_dataloader`、同一预处理与`cfg.postprocessor`、同一`candidate_box`转换。只替换COCO图像元信息与空annotations，batch1、workers0，不构造伪标签或评分Test。
- 使用已封存Test1000身份`runs/data/mmd-test1000-identity/identity.json`，不需要Test1000.zip。逐图导出缓存绑定checkpoint、源码/配方、输入图像SHA。恢复只推理缺失图像；完整候选缓存校验通过时不初始化CUDA。
- `project_version.zip`复用V09源码及依赖封装，追加本轮源码、冻结配置、R15实现及固定官方DEIMv2源ZIP（包括许可）。包含各版本manifest、test_ids、独立审计和逐文件SHA；不含数据、训练权重或环境目录。

## 本地验证与剩余准入

Mac：`tests/test_r20_production.py` **4项通过，32.571秒，exit_code=0**。日志：`runs/ops/r20-preparation/tests.{stdout,stderr}.log`及`tests.exit_code.txt`。最终追加版本独立配置后，封装专项1项再次通过（1.402秒，`package-final.exit_code.txt=0`）；未重复历史600图回放。

1. 两份冻结配置、checkpoint/epoch绑定和非法权重变更拒绝。
2. 非正方形图像尺寸、空标签COCO元信息及loader适配保留transforms。
3. 直接复用原始H600候选，对V10/V11各600图完整融合，与R20已有W4预测**逐框一致**；没有重新计算AP或重新开展研究。
4. 1000图**合成数据**的结果ZIP、独立逐行回放、代码ZIP、重复pack复用、完成验收与产物篡改拒绝。该测试mock了外部资产和源码集合，不冒称完成真实Test1000生产封装。

**Windows准入尚未执行。** 本机无pwsh，未实跑计划任务入口；本机也没有Windows RF独立环境、全套生产checkpoint或已封存Test1000文件，未将这些缺失当作需要重新下载的阻断。原机仍需CPU Check确认：

- V09原始缓存、R15真实checkpoint、现有依赖/源码、源ZIP和封存图像身份齐全。
- 官方原H600 loader与无标签适配loader的3张固定图像输入tensor、原尺寸逐值一致；不做模型forward或评分。
- 实际PowerShell入口和子进程日志可用。启动计划和执行前绑定源码指纹；不匹配即停止，不自动升级旧依赖。

R18当前状态来自用户报告：已进入正式48轮训练，首轮413秒且checkpoint成功。必须等其**训练、候选导出、评分、封存均成功**，`exit_code.txt=0`、状态`completed/terminal`、R18任务不再Running/Queued，且GPU阻塞进程为空、共享GPU mutex可立即取得，再由用户另行授权启动。启动和每次新导出前均只读检查这些条件；失败即退出，绝不中断R18。

## Windows增量部署

以下命令只交付，**本轮没有执行**。在Mac项目根目录运行，只推新增文件，不覆盖R18、R15或V09共享脚本：

```bash
python3 sync_windows.py push \
  --file r20_production.py \
  --file run_mmd_r20_production_windows.ps1 \
  --file mmd_r20_v10.json \
  --file mmd_r20_v11.json \
  --file tests/test_r20_production.py
```

Windows现有R15、V09依赖保持不变；如CPU Check发现不匹配，先据具体错误做最小诊断，不整体覆盖运行环境。无需向Windows推送研究预测或Mac运行目录。

## CPU检查、授权后启动与查询

建议R18完成后再运行CPU Check，避免共享机器的磁盘与CPU压力。CPU Check本身不触碰GPU，也不注册计划任务：

```bash
ssh tianxuan 'cd C:/Users/96451/projects/mmd; pwsh -NoProfile -File run_mmd_r20_production_windows.ps1 -Mode Check -JobId r20-cpu-check'
```

CPU Check产物与正式job目录隔离，即使使用相同JobId也不会阻塞后续Start。CPU Check日志：`runs/val/mmd-r20-production/cpu-check-r20-cpu-check/logs/V10|V11/preflight|adapter_check/`。如默认R18目录不是本次训练job，启动时把`-R18Job`改为实际已完成目录；不要为绕过检查指向未相关任务。

**仅在R18全部完成、CPU Check通过、用户另行授权以后执行：**

```bash
ssh tianxuan 'cd C:/Users/96451/projects/mmd; pwsh -NoProfile -File run_mmd_r20_production_windows.ps1 -Mode Start -JobId v10-v11-01 -R18Job runs/ops/r18-jobs/r18-night-01 -AuthorizeGPU'
```

计划任务独立于SSH连接，返回后可以断开。只回显启动状态、日志及退出码路径。普通Status不读取或输出推理进度条：

```bash
ssh tianxuan 'cd C:/Users/96451/projects/mmd; pwsh -NoProfile -File run_mmd_r20_production_windows.ps1 -Mode Status -JobId v10-v11-01'
```

不在交互终端tail训练/推理日志；需要诊断时增量拉回具体阶段stdout/stderr及process.json。

## 失败恢复与产物

同一JobId使用`-Resume`，必须保持源码、配置、Test身份不变；旧status/exit/failure/stop记录转入独立resume目录，原attempt日志不覆盖。已完成版本仅CPU验收，不重跑融合和推理；未完成版本重新执行必要阶段，导出按逐图缓存续跑，不重复已有图像的forward。

```bash
ssh tianxuan 'cd C:/Users/96451/projects/mmd; pwsh -NoProfile -File run_mmd_r20_production_windows.ps1 -Mode Start -JobId v10-v11-01 -Resume -AuthorizeGPU'
```

源码身份变化时拒绝自动迁移批准；先诊断。损坏或未完成的report不自动当成功缓存，原错误保留。Stop只影响本轮自身合作式停止文件：

```bash
ssh tianxuan 'cd C:/Users/96451/projects/mmd; pwsh -NoProfile -File run_mmd_r20_production_windows.ps1 -Mode Stop -JobId v10-v11-01'
```

每版独立目录：`runs/val/mmd-r20-production/job-v10-v11-01/V10/`、`.../V11/`，含：

- `preflight.json`、`adapter-check/report.json`；
- `deimv2-candidates/{identity.json,report.json,candidates.json.gz,images/*.json,images.json}`；
- `fused_predictions.json.gz`、`results.zip`、`project_version.zip`、`test_ids.json`；
- `frozen_config.json`、`submission_manifest.json`（含完整冻结配置、源码及候选身份）、`independent_audit.json`、`final_validation.json`、版本独立`exit_code.txt`。

日志：`attempt-NNN/V10|V11/<stage>/{stdout.log,stderr.log,process.json,exit_code.txt}`；主任务状态/退出码在job根目录。每个阶段独立子进程，stdout/stderr直接落不同文件，保留框架输出；GPU阶段使用现有Job Object子进程清理和共享mutex，释放后再做CPU融合/审计/封装。

完成后Mac拉回（对应源job已冻结，原始旧候选不需重复拉回）：

```bash
python3 sync_windows.py pull \
  --file runs/val/mmd-r20-production/job-v10-v11-01/plan.json \
  --file runs/val/mmd-r20-production/job-v10-v11-01/status.json \
  --file runs/val/mmd-r20-production/job-v10-v11-01/exit_code.txt \
  --file runs/val/mmd-r20-production/job-v10-v11-01/V10/results.zip \
  --file runs/val/mmd-r20-production/job-v10-v11-01/V10/project_version.zip \
  --file runs/val/mmd-r20-production/job-v10-v11-01/V10/submission_manifest.json \
  --file runs/val/mmd-r20-production/job-v10-v11-01/V10/final_validation.json \
  --file runs/val/mmd-r20-production/job-v10-v11-01/V11/results.zip \
  --file runs/val/mmd-r20-production/job-v10-v11-01/V11/project_version.zip \
  --file runs/val/mmd-r20-production/job-v10-v11-01/V11/submission_manifest.json \
  --file runs/val/mmd-r20-production/job-v10-v11-01/V11/final_validation.json
```

## 预计耗时与当前交付状态

尚无这条Test1000新导出流水线的实机轮速测量。以已完成DEIMv2 RGB1024单图验证路径作工程预算：**每版约10–20分钟，总体约30–60分钟**，包含两次1000图导出、旧缓存身份读取、CPU逐行回放及封装；这是未实测估计，不是保证。已完成图像可复用，失败恢复不重新forward已有图像。

当前交付：源码、两份冻结配置、Mac最小回归、状态更新及完整部署/启动/查询/恢复命令。研究与生产准备到此结束，等待用户后续授权；不自动提交平台，不依据线上反馈回调配方。
