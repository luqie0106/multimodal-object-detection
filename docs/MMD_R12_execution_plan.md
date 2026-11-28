# R11剩余部署与R12无人值守执行单

2026-11-27，日本时间。当前阶段只交付代码/命令；本文GPU命令均由用户在R10完成后手动执行，或显式手动启动等待R10的任务。未启动CUDA、未停止RTfull、未修改fusion、未自动提交。

## 1. 先解除R11权重下载阻断

Job `20261127-160534`退出80，用户已确认所有Python依赖安装成功、pip check通过，transformers4.51.3；失败点仅Google Drive网络连接。保留该Job，**不要重新执行Setup安装阶段**。新Finalize入口只检查源码、已安装依赖和版本、注册本地权重并写环境报告，不调用pip install或下载。

| 规模 | 固定源码README中的官方地址 | 项目固定本地名称（官方链接未给出原始下载文件名） |
|---|---|---|
| L | https://drive.google.com/uc?id=1PIRf02XkrA2xAD3wEiKE2FaamZgSGTAr | weights/pretrained/deim/deim_l_coco.pth |
| M | https://drive.google.com/uc?id=18Lj2a6UN6k_n_UzqnJyiaiLGpDzQQit8 | weights/pretrained/deim/deim_m_coco.pth |
| S | https://drive.google.com/uc?id=1tB8gVJNrfb6dhFvoHJECKOF5VpkthhfC | weights/pretrained/deim/deim_s_coco.pth |

Mac在项目根目录执行；仅下载小型gdown工具环境，不装Torch：

```zsh
python3 -m venv .r11-envs/mac-download
.r11-envs/mac-download/bin/python -m pip install --index-url https://pypi.tuna.tsinghua.edu.cn/simple gdown==5.2.0
mkdir -p weights/pretrained/deim
.r11-envs/mac-download/bin/gdown 'https://drive.google.com/uc?id=1PIRf02XkrA2xAD3wEiKE2FaamZgSGTAr' -O weights/pretrained/deim/deim_l_coco.pth
.r11-envs/mac-download/bin/gdown 'https://drive.google.com/uc?id=18Lj2a6UN6k_n_UzqnJyiaiLGpDzQQit8' -O weights/pretrained/deim/deim_m_coco.pth
.r11-envs/mac-download/bin/gdown 'https://drive.google.com/uc?id=1tB8gVJNrfb6dhFvoHJECKOF5VpkthhfC' -O weights/pretrained/deim/deim_s_coco.pth
shasum -a 256 weights/pretrained/deim/deim_{l,m,s}_coco.pth
python3 r12_local_weights.py --family deim
python3 sync_windows.py push \
  --file r11_deim_setup.py --file run_mmd_r11_windows.ps1 \
  --file r12_local_weights.py --file tests/test_r11_deim_setup.py \
  --file tests/test_r11_windows_runtime.ps1 \
  --file weights/pretrained/deim/deim_l_coco.pth \
  --file weights/pretrained/deim/deim_m_coco.pth \
  --file weights/pretrained/deim/deim_s_coco.pth \
  --file weights/pretrained/deim/local_weights.json
```

Mac实际下载完成前没有可报告的SHA256。传输manifest将记录URL、固定commit、本地名称、字节数与SHA256；Windows先比对Mac/Windows字节身份，再torch.load(map_location='cpu')确认COCO80分类头。这里没有独立公布的DEIM官方SHA256，不能把自行计算的transport hash说成官方认证哈希。失败.download文件保持原样；本地完整.pth优先使用，不接触失败.download。

Windows项目根目录 `C:\Users\96451\projects\mmd`：

```powershell
pwsh -NoProfile -File .\run_mmd_r11_windows.ps1 -Mode Finalize
pwsh -NoProfile -File .\run_mmd_r11_windows.ps1 -Mode Status
```

仅在Finalize最终退出0后执行：

```powershell
pwsh -NoProfile -File .\run_mmd_r11_windows.ps1 -Mode Prepare
pwsh -NoProfile -File .\run_mmd_r11_windows.ps1 -Mode Status
```

Prepare现在只进行DEIM的Train1400/H600转换，不再生成IR数据。IR代码/配置/手动入口保留，原R11 Queue已取消IR自动正式阶段；今晚统一使用R12 Queue。

## 2. Mac精确增量推送R12

```zsh
zsh r12_push.zsh
```

脚本列明全部新增文件与本轮R11增量，不上传数据、Torch wheel、环境、历史模型候选或checkpoint；实际推送会按既有同步器增量检查。当前Codex Work不具备SSH/Git remote访问，本次没有执行推送，也不重复排查网络。

## 3. Windows CPU验收与RF环境

先完成上一节的DEIM Finalize与Prepare。建议先做PowerShell CPU测试，确认解析/入口正确再启动环境任务：

```powershell
pwsh -NoProfile -File .\tests\test_r11_windows.ps1
pwsh -NoProfile -File .\tests\test_r11_windows_runtime.ps1
pwsh -NoProfile -File .\tests\test_r12_windows.ps1
pwsh -NoProfile -File .\tests\test_r12_windows_runtime.ps1
& .\.r11-envs\deim\Scripts\python.exe -m unittest discover -s tests -p test_r11_deim_setup.py -v
```

RFSetup使用现有DEIM Python3.10创建新venv，在同卷建立Torch文件硬链接；不重新下载或安装Torch，不改变DEIM与fusion。普通依赖清华源，解析、版本约束、拒绝Torch改动、确切wheel哈希安装、pip check与源码哈希核查自动执行。

```powershell
pwsh -NoProfile -File .\run_mmd_r12_windows.ps1 -Mode RFSetup
pwsh -NoProfile -File .\run_mmd_r12_windows.ps1 -Mode Status
```

等该Job退出0，查看真实磁盘报告：

```powershell
Get-Content .\.r12-envs\rfdetr\environment.json
Get-Content .\.r12-envs\rfdetr\pip-plan.json
& .\.r12-envs\rfdetr\Scripts\python.exe .\r12_rfdetr.py environment
```

`shared_logical_bytes`是避免重复存储的Torch逻辑payload；`new_environment_allocated_bytes`为Windows实际文件分配量（不含目录/MFT/pip缓存），这些数值尚待实机取得。硬链接不是原地写隔离：今后两边都禁止修改/升级/强制重装共享Torch。源码和DLL被编辑会影响两边；独立metadata与RF依赖不会产生整环境继承。跨卷/不支持硬链接会显式失败，禁止脚本静默复制数GB。若采用完全独立安装，额外成本需按共享报告的Torch payload实测值计入，当前没有自动安排该路径。

## 4. RF权重：优先Mac下载与本地注册

RF的官方完整检测权重位于Roboflow，不需要Drive/GitHub/HF。

Mac：

```zsh
mkdir -p weights/pretrained/rfdetr
curl --fail --location 'https://repo.roboflow.com/rfdetr/medium_coco/checkpoint_best_regular.pth' --output weights/pretrained/rfdetr/rf-detr-medium.pth
curl --fail --location 'https://repo.roboflow.com/rfdetr/small_coco/checkpoint_best_regular.pth' --output weights/pretrained/rfdetr/rf-detr-small.pth
shasum -a 256 weights/pretrained/rfdetr/rf-detr-{medium,small}.pth
python3 r12_local_weights.py --family rf
python3 sync_windows.py push \
  --file weights/pretrained/rfdetr/rf-detr-medium.pth \
  --file weights/pretrained/rfdetr/rf-detr-small.pth \
  --file weights/pretrained/rfdetr/local_weights.json
```

`r12_local_weights.py`同时核查固定官方registry提供的MD5，不匹配不生成Mac注册记录。Windows执行本地注册：

```powershell
pwsh -NoProfile -File .\run_mmd_r12_windows.ps1 -Mode RFWeights
pwsh -NoProfile -File .\run_mmd_r12_windows.ps1 -Mode Status
```

RFWeights存在本地正确文件时不下载，会比对官方MD5与Mac SHA256后写registry.json；仅文件缺失时才从同一个已固定Roboflow URL下载，不设多镜像兜底。模型初始化/恢复均指向本地完整checkpoint；如果实际版本请求HF或GitHub额外模型文件，停止并根据明确资产URL/固定revision补充Mac下载manifest，不允许偷偷访问main或随机初始化。

RF数据Prepare（CPU）：

```powershell
pwsh -NoProfile -File .\run_mmd_r12_windows.ps1 -Mode Prepare
pwsh -NoProfile -File .\run_mmd_r12_windows.ps1 -Mode Status
& .\.r11-envs\deim\Scripts\python.exe .\r12_preflight.py --profile L-1024-b2
```

RF合规性是正式准入的独立阻断项：仅“允许COCO初始化”不足以自动覆盖DINOv2的LVD-142M预训练。先获得主办方规则/书面确认，再将模板复制到活动路径并人工填写真实证据，不能把模板的approved=false直接改true来绕过核实。

```powershell
Copy-Item .\mmd_r12_rf_compliance.template.json .\weights\pretrained\rfdetr\compliance.json
notepad .\weights\pretrained\rfdetr\compliance.json
& .\.r12-envs\rfdetr\Scripts\python.exe .\r12_rfdetr.py preflight --profile M-768-b2-a8
```

准备/验收日志与Job记录均保留；每项退出0才算该项完成，不把“任务已启动”当成功。

## 5. 用户手动启动CUDA准入

禁止现在由Agent执行。R12会核对RTfull Job20261127-082551为正式Train，并等待其全部阶段退出0、最终completed且互斥锁释放，不会终止或重启它。共享GPU锁和活动Python CUDA进程检查继续有效。

优先在睡前单独完成两族Smoke：

```powershell
pwsh -NoProfile -File .\run_mmd_r12_windows.ps1 -Mode Admit -AfterR10JobId 20261127-082551
pwsh -NoProfile -File .\run_mmd_r12_windows.ps1 -Mode Status
```

如只验一个模型族：

```powershell
pwsh -NoProfile -File .\run_mmd_r12_windows.ps1 -Mode DEIMSmoke -AfterR10JobId 20261127-082551
pwsh -NoProfile -File .\run_mmd_r12_windows.ps1 -Mode RFSmoke -AfterR10JobId 20261127-082551
```

只能串行发起GPU作业；不要同时启动上述两条。可用 `-Profile L-1024-b2` 或 `-RfProfile M-768-b2-a8` 限定某一个预注册配置；不指定则按冻结次序做有限显存准入。每组完整epoch1→保存→恢复epoch2→24图导出，比较optimizer/EMA/global-step推进，状态FP32/finite、LR/moments/scheduler/scaler保持以及reserved余量>=512MiB。没有匹配准入记录，不允许正式训练。

## 6. 一次启动无人值守正式队列

两族已准入后：

```powershell
$night = Get-Date -Format 'yyyyMMdd-HHmmss'
$night
pwsh -NoProfile -File .\run_mmd_r12_windows.ps1 -Mode Queue -JobId $night -AfterR10JobId 20261127-082551
```

如果R10睡前尚未结束，全部CPU准备和RF比赛合规性已完成，可一次手动启动自动等待/准入/正式训练：

```powershell
$night = Get-Date -Format 'yyyyMMdd-HHmmss'
$night
pwsh -NoProfile -File .\run_mmd_r12_windows.ps1 -Mode Queue -AutoAdmit -JobId $night -AfterR10JobId 20261127-082551
```

AutoAdmit先RT1400 TTA及受控评分，再自动完成缺失的DEIM/RF Smoke准入，随后DEIM100轮→导出/单独与融合评分→RF100轮→导出/单独与融合评分→联合CPU评分。已存在匹配Smoke会复用，不重复GPU验收。显存候选耗尽的模型族记失败并跳过其正式与依赖阶段，继续其他已准入独立模型；不得把失败当成功。RT TTA与DEIM冻结配方均保持；没有IR训练、没有重复原版D-FINE。

所有任务采用Windows计划任务（Interactive/Limited，必须保持登录会话；锁屏可以，注销不可以）、无限执行时限、共享互斥、阻止空闲睡眠、子进程Job Object、stdout/stderr直写文件。断开SSH不终止任务。此处没有20小时强制kill；仅系统/用户主动操作能中断健康训练。

## 7. 监控、停止、恢复

以下 `$night` 必须填回启动时打印的JobId；状态命令不流式输出训练进度条。

```powershell
pwsh -NoProfile -File .\run_mmd_r12_windows.ps1 -Mode Status -JobId $night
Get-Content "runs/val/mmd-r12-jobs/job-$night/stages.json"
Get-Content "runs/val/mmd-r12-jobs/job-$night/failures.json"
```

停止为epoch边界协作停止，保留full checkpoint和原始退出码；不得为本任务停止RTfull：

```powershell
pwsh -NoProfile -File .\run_mmd_r12_windows.ps1 -Mode Stop -JobId $night
```

队列退出后，在来源/配方/数据/环境身份未变且checkpoint有效时：

```powershell
pwsh -NoProfile -File .\run_mmd_r12_windows.ps1 -Mode Queue -JobId $night -Resume
```

恢复已完成阶段不会重推理历史缓存；未启动的正式模型可正常开始，已存在run必须具备有效full checkpoint。已知CUDA_OOM/native crash/commit耗尽在拥有的进程树完全退出并通过资源/CUDA健康检查后继续下一独立模型，不自动反复续训失败模型；共享输入、依赖、GPU或未知异常停止并保留原始记录。缺失checkpoint或部分损坏导出不能假装可恢复；先核对原始日志，必要时显式保留失败输出后重新启动对应独立阶段。

仅RF训练手动恢复（必须确保没有其他GPU任务，通常优先恢复整个队列）：

```powershell
# 用实际已准入profile和run名字替换，stdout/stderr分别直写文件。
$rfRun = "mmd-r12-rf-M-768-b2-a8-$night-train"
& .\.r12-envs\rfdetr\Scripts\python.exe .\r12_rfdetr.py fit --name $rfRun --profile M-768-b2-a8 --resume 1> "runs/val/r12-rf-manual.stdout.log" 2> "runs/val/r12-rf-manual.stderr.log"
$LASTEXITCODE | Set-Content "runs/val/r12-rf-manual.exit_code.txt"
```

此手动同步命令不替代后台调度器，也不承诺断线存活；需要无人值守/SSH启动必须使用上面的Queue恢复。正式RF导出/评分CLI如下，训练run必须completed，输出目录必须新建：

```powershell
& .\.r12-envs\rfdetr\Scripts\python.exe .\r12_rfdetr.py collect --name $rfRun --profile M-768-b2-a8 --output "runs/val/r12-rf-export-$night"
& C:\Users\96451\.conda\envs\fusion\python.exe .\r12_candidate_eval.py --candidate-family rf --candidate-dir "runs/val/r12-rf-export-$night" --output "runs/val/r12-rf-score-$night"
```

批量推理请由Queue负责后台日志；这些CLI用于故障后单阶段受控恢复，不应与Queue并行运行。

## 8. 拉回完整证据

Mac，Job完成或协作停止后，用实际 `$night` 替换：

```zsh
night=实际JobId
mkdir -p runs/val/mmd-r12-jobs
scp -r "tianxuan:C:/Users/96451/projects/mmd/runs/val/mmd-r12-jobs/job-$night" runs/val/mmd-r12-jobs/
python3 sync_windows.py pull \
  --file weights/pretrained/deim/registry.json \
  --file weights/pretrained/rfdetr/registry.json \
  --file .r12-envs/rfdetr/environment.json \
  --file .r12-envs/rfdetr/pip-freeze.txt \
  --file .r12-envs/rfdetr/pip-plan.json
```

Job目录含计划/状态、准入检查输出、24图preview、H600完整原始候选、comparison/predictions以及所有原始stdout/stderr/exit_code/process/telemetry。不会顺带拉数据或全部大checkpoint。训练checkpoint位于 `runs/rgbdt/mmd-r12-{deim,rf}-<profile>-<JobId>-{smoke,train}`；需做张量审查时按准入记录中的精确run单独拉取。R11 Finalize证据另按其新JobId精确拉回，不覆写失败Job160534。

## 9. 20小时资源估算与停止条件

没有RF/DEIM目标GPU实测，不能给出假“预计16–20小时”。准入后用遥测代入：

`总时长 ≈ RT-TTA + 100×DEIM每epoch秒数 + 100×RF每epoch秒数 + 导出/CPU评分 + 未完成Smoke`。

Smoke的epoch计时不含每10轮H600验证的全部成本，因此RF正式预估应再加入10次验证；模型启动/Windows文件加载也有额外开销。以下仅为预算情景，不是测量：

| DEIM每轮假设 | RF每轮假设 | 纯正式训练合计 | 含TTA/导出/评分/Smoke |
|---|---|---|---|
| 240s | 180s | 11.67h | 另加实测辅助耗时 |
| 480s | 360s | 23.33h | 很可能超过20h，允许顺延 |
| 600s | 600s | 33.33h | 允许顺延，健康训练不终止 |

准入须同时满足：离线Finalize/Prepare成功、RF包/NTFS/磁盘实机验收、完整预训练谱系比赛批准、R10所有GPU阶段结束、真实CUDA save/resume/export成功、>=512MiB显存余量、磁盘实测checkpoint工作空间足够。明确未达到的门槛是阻断项，不能输出GO伪装已验证。

本地测试证据：`runs/val/mmd-r12-local-tests.log`，40项Python CPU回归通过；Python编译与git diff --check通过。PowerShell/Windows/NTFS/CUDA均未在本机执行，Windows测试命令已列出。后续只按新失败继续修复，不重复延长研究。
