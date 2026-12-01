# MMD R29：V12 / V13 试验性提交生产准备

日期：2026-12-01。**冻结实现及封存候选检查已准备；等待用户另行授权GPU窗口。** 当前正式最佳V10 57.5%，H600冻结基准58.4621190008%。科学结案及用户试验性提交决议见[交叉审查](MMD_R29_cross_review.md)。

## 1. 实施入口与冻结配置

| 文件 | 职责 |
|---|---|
| `mmd_r29_v12.json` | V12 / Replace-A四窗配方，科学未准入标志保留 |
| `mmd_r29_v13.json` | V13 / Replace-B自适应两窗配方，同批冻结 |
| `mmd_r29_production_assets.json` | V10正式Job、16路原始候选SHA、原权重/顺序、生产资源上限 |
| `r29_astra_production.py` | `check`封存核查；`collect`共享四窗；`finish`两版CPU融合、回放、打包 |
| `r29_astra_production_windows.ps1` | Check / Start / Run / Wait / Status，计划任务、日志、GPU锁及临时防睡眠 |
| `r29_astra_production_contracts.py` | 7项CPU合同，含1000图合成双版打包及中断/重复完成恢复 |

配置文件SHA256：

```text
mmd_r29_v12.json
9bfd782311d55cc09eb8d50fb03932551439b742cc005682567198de281ef294
mmd_r29_v13.json
ce98197507977095839e19e85d059cde446a4945033f33bcb5f30ca28d0b9203
mmd_r29_production_assets.json
b76825ae1f282ea675c5c4e5801b2c8bddb30aa319ec7f46b2fd4a982253b2d5
```

原科学配置/实现按SHA绑定，`r29_astra_protocol.json`、`r29_astra_core.py`、`r29_astra_infer.py`分别为：

```text
8af7bb2f37e625681ed01fc88ba375d30e5fc6f095b7fd1a49a4d60647ab0df7
01021fd265422dcc1aca2bf9662ff23842ce5b24a24e49be8daa1d1a5c441b45
4ee6d2dffa6d69a94b9be734e2273d6906a339161c405f5923563c9e085d8eff
```

原协议中的`local_weight=2`仍描述已结束的新增成员科学实验；生产适配器明确使用新独立配置中的**替换W、权重4**。窗口、过滤、原生推理和同亲本NMS仍直接复用原冻结实现。

## 2. 生产数据流

1. 读取封存1000图身份，验证原始RGB的SHA；不发现新数据集或读取Test标签。
2. 对每图生成原四角窗口：长宽均为原图的0.625并向上取整，保持原图比例；原生变换输入RGB square1024、FP32、batch1、官方Normalize及原生flattened query-class top300。
3. **在任何局部输出生成/读取前**，按原Best87整图原始候选及原RGB计算B两窗，保存全部1000图的`shared/plan.json`。恢复时重算同一确定性计划并要求逐值一致。
4. 每图四窗各一次前向，共4000次；保存300行原始裁片像素坐标、过滤后全图归一化候选、拒绝计数、窗口身份、计划SHA及payload SHA。原人工边界8输入像素、最大框边比例0.6、candidate floor .001、坐标恢复完全沿用。
5. `collect`进程退出，释放共享GPU锁；`finish`在CPU环境独立执行。A用四窗，B只取预定两窗，额外GPU前向0次。
6. `local=NMS.70(所用窗口接受行)`；`enhanced=NMS.70(全图完整原始行+local)`，不提前截断到100。
7. 用`enhanced`替换最后一个W槽位。12路YOLO原权重×3.5/11，总3.5；R/D/F/W为2/2/4/4，总15.5。其余15路使用原封存候选及原类内NMS；原成员顺序保持。
8. 原WBF .75、avg、allows_overflow=False；原WBF skip threshold .001、最终confidence > float32(.001)、12类、全图top100。两版分别完成1000 TXT归档、独立候选重组逐TXT回放及代码ZIP SHA校验。

V10正式源：`runs/val/mmd-r20-production/job-20261130-160346/V10/`。manifest SHA为`c8b6c09c34b8d63b7f1a6964b02886123a19a7dc43817b7fe3e8adea84b9c4f2`；Best87整图候选SHA为`e7eac40874bf4087985ccbbf1f2872d9902800ae2180c9154e7a4932c187998c`。16路完整路径和SHA在资产JSON中。

## 3. 已完成的必要检查

- Windows元数据Check退出0；核对V10/V09生产来源、1000官方ID、全部16路候选SHA、12路YOLO sidecar及原Best87报告身份。
- 封存候选共16路，W为298561行，R/D各300000行，F为296890行；其余逐路行数写入`ready.json`。
- 旧YOLO原始行中有3774个零高度边界行：a1152=109、b1152=415、r1full_1280=1120、r1full_1280_flip=1302、f3_b2long_1280=828。首轮Check因此失败；适配器改为原样保留，后续沿原WBF预过滤处理，未改写原缓存。首轮stderr保留为`check01-stderr.log`。
- 代码依赖封装从真实V10代码ZIP读取，并加入当前适配器及其依赖闭包；530个源文件身份已核对，包含启动器及冻结JSON。
- 本地7项合同全部通过（最终一次4.442秒）：配置冻结、截断前增强池、原B选择、窗口SHA恢复、历史退化行保留、1000 TXT/代码包、双版finish回放与重复恢复；后者覆盖残留半写预测包。
- 复用R29真实8图Smoke及600图整图控制逐值完全一致证据。模型/变换源身份仍与已执行Smoke一致。
- 本次Check只读封存候选、身份元数据、报告及代码ZIP；没有枚举或打开Test1000图像，没有检测器前向/CUDA。当前没有注册或启动V12/V13计划任务，没有生成正式提交产物。

证据目录（Mac/Windows相同相对路径）：`runs/research/mmd-r29-astra/production-preparation/`。最终Check绑定和日志见本文末尾。全部运行数据、日志及证据仍由现有`runs/`忽略规则保护。

## 4. GPU与端到端预算

| 项目 | 已测依据／冻结生产预算 |
|---|---|
| 设备/环境 | R29已用RTX5050 Laptop约8GB；`.r11-envs/deim`，torch2.7.1+cu128 |
| 已测局部推理 | 2400次局部前向+后处理428.216秒，平均178.423ms/次 |
| 本次新增前向 | **4000次**；V13复用其中2000次；已有整图/其他亲本0次 |
| 纯前向+后处理估计 | 428.216×4000/2400 = **713.693秒，11.90分钟** |
| GPU阶段墙钟规划 | 约16–20分钟，含加载、校验、变换、缓存读写；为外推估计 |
| 累计GPU阶段预算 | **1800秒（30分钟）**；恢复累计计费，不重置 |
| 已测显存峰值 | allocated **313.747MiB**，reserved **422MiB** |
| 本次显存上限 | torch峰值reserved **4GiB**；桌面占用不计入此torch统计 |
| CPU融合与双版回放/打包 | CPU线程最多2、BelowNormal；规划5–10分钟，实际待执行记录 |
| 整体调度预留 | 正常约25–35分钟，保守按**45分钟**含计划生成及CPU尾段；不是已测完成时间 |

GPU阶段计时从模型加载前开始，包含缓存检查/写入；先行B计划生成和末尾CPU融合另计。预算在新窗口前检查，允许在途单窗完成；硬退出/断电留下未完成预算项时暂停自动恢复并核算已用时长，不能删除预算文件绕过上限。

调度：确认R28 Smoke完成且正式100轮尚未启动后，再给本任务授权。Start和Run检查R28任务、现有Python工作负载及GPU进程，非阻塞获取`Local\MMD-R5A-GPU`；忙则退出。任务以Interactive/Limited本地计划任务运行，可断开SSH；保持Windows用户登录。临时SYSTEM_REQUIRED允许熄屏，结束撤销，不改永久电源配置。

**交接时刻区分：**`gpu_released.json`表示检测器进程退出、锁已释放；R28现有启动器还会拒绝其他运行中的MMD任务/Python，故默认完整串行，等本任务最终退出0再按R28既有命令开始100轮训练。CPU尾段纳入上面的交接预算，GPU不会继续持有；本轮未修改R28启动器。

## 5. 精确启动／等待／恢复命令

以下在Mac项目根执行，SSH别名`tianxuan`，Windows项目根`C:/Users/96451/projects/mmd`。**Start命令仅在用户明确批准GPU生产窗口后执行。** 两版由一个Job共同产出，无需逐版启动。

### 元数据核查（CPU；已完成，可在资产变更时复核）

```bash
ssh -o BatchMode=yes tianxuan "pwsh -NoProfile -ExecutionPolicy Bypass -File C:/Users/96451/projects/mmd/r29_astra_production_windows.ps1 -Mode Check"
```

### 授权后一次启动

```bash
ssh -o BatchMode=yes tianxuan "pwsh -NoProfile -ExecutionPolicy Bypass -File C:/Users/96451/projects/mmd/r29_astra_production_windows.ps1 -Mode Start -JobId v12-v13-01 -AuthorizeGPU"
```

计划任务：`MMD-R29-V12-V13-v12-v13-01`。启动立即返回状态和日志路径；真实工作负载stdout/stderr直接进入独立文件，进度条保留在日志中。`collect`使用DEIM解释器，`finish`使用`C:/Users/96451/.conda/envs/fusion/python.exe`且CUDA_VISIBLE_DEVICES=-1。

### 等最终退出码（事件阻塞，可断开后重连）

```bash
ssh -o BatchMode=yes tianxuan "pwsh -NoProfile -ExecutionPolicy Bypass -File C:/Users/96451/projects/mmd/r29_astra_production_windows.ps1 -Mode Wait -JobId v12-v13-01"
```

### 单次状态查询

```bash
ssh -o BatchMode=yes tianxuan "pwsh -NoProfile -ExecutionPolicy Bypass -File C:/Users/96451/projects/mmd/r29_astra_production_windows.ps1 -Mode Status -JobId v12-v13-01"
```

### 原Job恢复

```bash
ssh -o BatchMode=yes tianxuan "pwsh -NoProfile -ExecutionPolicy Bypass -File C:/Users/96451/projects/mmd/r29_astra_production_windows.ps1 -Mode Start -JobId v12-v13-01 -AuthorizeGPU -Resume"
```

恢复保留原Job和配置：完整窗口校验后复用，仅补缺失窗口；分片原子写入，半写`.tmp`不视为完成。共享index完整则校验缓存后直接进入CPU融合，无模型加载/前向。预测及代码ZIP经临时包验证后原子落盘；已有正式ZIP逐行/逐文件校验，不以重写掩盖不一致。每次attempt独立日志，旧退出码转存，源身份不同则拒绝混用。

正常异常/边界停止会封存累计用时后可恢复；硬杀进程/断电的未完成预算项需先依据原日志核算。保留原始失败日志，不改推理或融合参数。`stop.requested`是已有的窗口边界停止文件，恢复前须确认并清除确实已处理的停止请求。

## 6. 产物与拉回

Windows根目录：`runs/val/mmd-r29-production/v12-v13-01/`。

```text
identity.json                         两版/源码/资产共享绑定
gpu_budget.json                       累计阶段用时与恢复次数
exit_code.txt                         最终工作负载退出码
shared/plan.json                      原图SHA、四窗、B选择依据及结果
shared/views/<stem>/<0..3>.json.gz     4000份逐窗口原始/接受候选
shared/index.json                     覆盖、SHA、计时、显存峰值
attempt-*/authorization.json          本次授权记录
attempt-*/source/                     入口与生产配置快照
attempt-*/collect/{stdout,stderr}.log  共享GPU阶段独立日志
attempt-*/finish/{stdout,stderr}.log   两版CPU阶段独立日志
attempt-*/gpu_released.json            GPU释放时间
attempt-*/final.json                   最终状态、临时电源请求释放
V12/results.zip                       V12正式预测包
V12/project_version.zip               V12对应代码包
V13/results.zip                       V13正式预测包
V13/project_version.zip               V13对应代码包
```

每个版本另有`frozen_config.json`、`test_ids.json`、`fused_predictions.json.gz`、`submission_manifest.json`、`independent_audit.json`、`final_validation.json`。代码包单顶层目录分别为V12/V13，内部`SHA256.json`覆盖源码和该版溯源记录；数据、权重和候选缓存为外部SHA绑定资产。

两版都完成、最终退出0后拉回（以下不启动任何推理）：

```bash
remote='tianxuan:C:/Users/96451/projects/mmd/runs/val/mmd-r29-production/v12-v13-01'
local='runs/val/mmd-r29-production/v12-v13-01'
mkdir -p "$local/shared"
scp -O -o BatchMode=yes -r "$remote/V12" "$remote/V13" "$local/"
scp -O -o BatchMode=yes "$remote/identity.json" "$remote/gpu_budget.json" "$remote/exit_code.txt" "$local/"
scp -O -o BatchMode=yes "$remote/shared/plan.json" "$remote/shared/index.json" "$local/shared/"
scp -O -o BatchMode=yes -r "$remote/attempt-*" "$local/"
```

4000份共享候选保留原机支持恢复和复现。正式预测ZIP及代码ZIP拉回后核对各版`final_validation.json`中的SHA，并重新检查归档格式：

```bash
/Users/hualaiwu/.conda/envs/fusion/bin/python - <<'PY'
from pathlib import Path
import json, hashlib
from make_results_zip import check_archive
from r4b_submission import verify_package
root=Path('runs/val/mmd-r29-production/v12-v13-01')
assert int((root/'exit_code.txt').read_text(encoding='utf-8-sig')) == 0
for version in ('V12','V13'):
    p=root/version
    v=json.loads((p/'final_validation.json').read_bytes())
    assert v['passed'] and v['exit_code']==0 and v['images']==1000
    for name,key in [('results.zip','results_sha256'),('project_version.zip','project_sha256')]:
        assert hashlib.sha256((p/name).read_bytes()).hexdigest()==v[key],(version,name)
    stems=[Path(n).stem for n in json.loads((p/'test_ids.json').read_bytes())]
    assert len(check_archive(p/'results.zip',stems))==1000
    assert verify_package(p/'project_version.zip')[0]==version
    print(version,'pull-back verified')
PY
```

只将各版本自身的`results.zip`作为该次预测包，保持文件名；代码包与对应版本配对。两版在任何线上反馈前固定，反馈不修改任一配方。正式执行后另行交付真实资源、SHA和结果报告；目前停在准备状态。

## 7. 最终准备封存

- 最终Windows Check：`prepare03`，日志目录`logs/check-20261201T104605727Z/`，**退出0、stderr为空**。在预测ZIP改为临时验证后原子落盘后重新执行，绑定的是最终实现。
- `ready.json`：1000图身份、16路原始候选共**1747636行**、3774个历史退化行原样保留、530个代码文件身份；`no_test_image_access=true`、`no_detector_forward=true`、`gpu_started=false`。
- 最终`ready.json`与成功日志已拉回Mac；Mac上的两个配置、资产JSON、生产Python和Windows入口SHA均与该记录一致。
- `git diff --check`及本次新增文件的空白检查通过。文件已部署Windows；未执行Git提交或推送。

```text
ready.json
0643699d22b45fa4f0dd7ac6c0dd896ff153b3b4ee4cebf667f23ca556c8a3e3
r29_astra_production.py
4dcec6e778771dae2d5b2807ba28d853d72cfc711c44179892eebbd365e252f5
r29_astra_production_windows.ps1
15c9cc5b3bb4433a471f433aafadb8f9b46f47829d2f7cfcbef670a5e5d738b0
```
