# MMD R26 → Claude 正式执行交接

日期：2026-12-01。**本地实施阶段结束。Claude接手真实Windows CUDA准入、正式串行执行及必要工程修复。** 无需继续R25研究，也不等待Codex在线。冻结依据：[R25结案](MMD_R25_cross_review.md)、[R26实施报告](MMD_R26_implementation_report.md)、`mmd_r26.json`。

**执行后增补（2026-12-01）：本轮已完成并结案，不再次启动。** 任务最终退出0，A融合未准入、B内部闸门失败并跳过迁移；实际GPU2619.655秒。工程修复、原始结果及完整证据见 [R26执行报告](MMD_R26_execution_report.md)。以下保留原执行/恢复操作说明。

正式最佳V10=57.5%，H600=58.4621190008%；不改V10、不访问Test1000、不产生V12、不训练完整亲本。两路线独立，任何通过都仅支持进一步独立验证，不直接生产。

## 1. 当前准入与现有资产

已通过12项CPU合同、实际官方ResNet18小batch前/反向、完整600图Identity回放/评分、内部三个分区打乱可构造性、A44167个DEIM成员出现项的严格分布置换。未运行Windows/CUDA。无需重复R25 Oracle/bootstrap/缓存头诊断。

Windows根 `C:/Users/96451/projects/mmd`，SSH别名`tianxuan`：

| 用途 | 既有环境/资产 |
|---|---|
| CPU、B训练/推理 | `C:/Users/96451/.conda/envs/fusion/python.exe`；实际R24曾为torch2.12 dev/cu128，保存真实版本，不盲目对齐Mac |
| A原生DEIM导出 | `.r11-envs/deim/Scripts/python.exe`；沿用R15/R20实际环境与原生loader/EMA校验 |
| 场景及路径 | `runs/cache/mmd-r24-v1/data/manifest.json`，只复用图像/场景划分，不调用R24prepare或特征库 |
| RGB/Train标签 | `datasets/Train2000/{visible,labels}` |
| B预训练 | `resnet18-f37072fd.pth`，SHA `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec` |
| A EMA | `runs/rgbdt/mmd-r15-deimv2-large-1400-20261129-003315-queue/best.pth`；SHA `9c07f225367b47120a10c93e588d62f496ebe439d42cd519a017e26293c71eb3` |
| A配置/source | 同run的`effective_config.yml`；`mmd_r15_deimv2.json`；已pin的DEIMv2源目录/zip及`runs/data/mmd-r11-coco` |
| V10基准 | `runs/val/mmd-r23-codex/predictions/base.json.gz`，SHA `4740185dd498b7d49db210f8f525d863cd9b6fdddc11183b4eb7ddeee1943e8e` |
| 原候选 | `docs/MMD_R14_assets.json`各原始候选；W为`runs/val/mmd-r15-jobs/job-20261129-003315/deimv2-large-1400/best/candidates.json.gz` |

不需同步检测器权重、整套源码框架或R24特征缓存。骨干/DEIM加载使用既有原始身份校验；不新增环境、不下载资产。

## 2. 精确增量同步（Mac）

从项目根执行。此清单包含R26新增文件、实际使用的本地Python依赖闭包、交接文档；`sync_windows.py`只传变化项。第三方`engine/ultralytics`源树与数据/权重不在清单。

```bash
/Users/hualaiwu/.conda/envs/fusion/bin/python r26_pipeline.py delivery \
  --config mmd_r26.json --output runs/ops/mmd-r26-delivery
/Users/hualaiwu/.conda/envs/fusion/bin/python - <<'PY'
import json, subprocess, sys
from pathlib import Path
d=json.loads(Path('runs/ops/mmd-r26-delivery/push.json').read_bytes())
cmd=[sys.executable,'sync_windows.py','push']
for name in d['files']:
    cmd.extend(['--file',name])
subprocess.run(cmd,check=True)
PY
```

`push.json`列逐文件SHA及required既有资产路径。对其他活跃任务使用的共享helper不得热覆盖；R26新核心从每次revision快照导入，旧公共helper仍从项目根导入（R15的ROOT依赖此路径），所有依赖哈希记录在`source/<revision>/source_manifest.json`。该设计不是全源码隔离；R26运行期间保持公共helper稳定。

## 3. 原机CPU入口检查

在Windows PowerShell本地执行，或由Claude经SSH执行此相同块。测试不使用CUDA，不安装依赖。日志保存在本次ops目录；若目录已存在使用新的时间戳。

```powershell
Set-Location C:/Users/96451/projects/mmd
$py='C:/Users/96451/.conda/envs/fusion/python.exe'
$dir='runs/ops/mmd-r26-cpu-'+[DateTime]::UtcNow.ToString('yyyyMMddTHHmmssZ')
New-Item -ItemType Directory -Path $dir | Out-Null
$parseErrors=$null
[void][Management.Automation.Language.Parser]::ParseFile((Resolve-Path run_mmd_r26_windows.ps1),[ref]$null,[ref]$parseErrors)
if($parseErrors){$parseErrors | Out-File "$dir/parser-errors.txt"; throw 'R26 PowerShell parse failed'}
$env:PYTHONPATH=(Get-Location).Path
& $py tests/test_r26_contracts.py 1> "$dir/stdout.log" 2> "$dir/stderr.log"
$code=$LASTEXITCODE
Set-Content "$dir/exit_code.txt" -Value $code
"Workload exit code: $code; logs: $dir/stdout.log, $dir/stderr.log"
```

下一步CPU prepare会重建**R26需要的**全成员身份/关联并验收Identity，不重做任何Oracle。该步骤不检查CUDA，也不获取GPU mutex。

## 4. 独立Windows启动顺序

所有`Start`立即返回，计划任务在SSH断开后继续；Windows用户会话需保持登录（与现有启动器相同Interactive计划任务机制）。stdout/stderr直接写文件，进度条只留日志，不流式输出SSH终端。`Status`只显示状态、日志路径和已落盘的最终退出码。

### 4.1 CPU prepare

```bash
ssh tianxuan 'pwsh -NoProfile -NonInteractive -File C:/Users/96451/projects/mmd/run_mmd_r26_windows.ps1 -Mode Start -Phase prepare'
ssh tianxuan 'pwsh -NoProfile -NonInteractive -File C:/Users/96451/projects/mmd/run_mmd_r26_windows.ps1 -Mode Status -Phase prepare'
```

等退出0后进入Smoke。prepare会完成两路线Identity评分，H600基准必须严格等于.5846211900083598；复用内部1096/304图划分，训练/验证对象8175/2214，内部scene交集0，共享历史Train/H600场景232。

### 4.2 真实CUDA Smoke

```bash
ssh tianxuan 'pwsh -NoProfile -NonInteractive -File C:/Users/96451/projects/mmd/run_mmd_r26_windows.ps1 -Mode Start -Phase smoke'
ssh tianxuan 'pwsh -NoProfile -NonInteractive -File C:/Users/96451/projects/mmd/run_mmd_r26_windows.ps1 -Mode Status -Phase smoke'
```

Smoke执行：

- A固定前3图：Best87 EMA，原生1024 FP32 eval；hook开/关分类与框张量精确相等；原始query-class top300转换候选逐值等于历史文件；物理分布均值还原。
- B三个模式各6批：官方ResNet18、AMP训练有限梯度、checkpoint/optimizer/scaler保存恢复、精修有限值；reserved≤6GiB；记录训练吞吐外推。
- 不在Smoke以H600 AP/R²挑参数。Smoke通过落`smoke.json`；真实GPU可用性仅在上述实际GPU子阶段检查。

Claude读取 `A/native-smoke/index.json` 与 `B/cuda_smoke.json`，确认完整三个对照及条件迁移有可行预算。总预算硬上限3.5小时，包含Smoke及失败。推荐A导出≤.5小时，B内部≤1小时，条件迁移/必要确认≤2小时；总量内可重分配。当前固定B每模式6×8192样本；不得删对照/少轮次/换精度语义来凑预算。预算预计不足则停止并报告。

共享锁为`Local\MMD-R5A-GPU`。nvidia-smi只写`gpu_diagnostic.txt`，WDDM桌面进程不当训练冲突。不得删除/抢占其他任务锁。CUDA Smoke环境问题由Claude作有界根因修复，保留失败日志，不升级依赖“碰碰运气”。

### 4.3 一次正式串行链

```bash
ssh tianxuan 'pwsh -NoProfile -NonInteractive -File C:/Users/96451/projects/mmd/run_mmd_r26_windows.ps1 -Mode Start -Phase run'
ssh tianxuan 'pwsh -NoProfile -NonInteractive -File C:/Users/96451/projects/mmd/run_mmd_r26_windows.ps1 -Mode Status -Phase run'
```

自动顺序：

1. A导出600图、原始候选精确一致；保存原生分布分片。
2. CPU新增信息诊断。控制尺寸/分数/几何/LQE后的场景外残差相关<.10或正向不足4/5折，停止A；≥.20达参考门槛；中间区间仅执行已冻结的廉价矩阵，不扩展。
3. 若允许，Geometry→Distribution→Distribution-shuffle，每项融合→评分→独立result；随后场景配对统计，A结案。
4. B Identity内部验证→Geometry训练/验证→Image-aware训练/验证→Image-shuffle训练/验证→内部闸门。
5. **仅B闸门通过**才从相同固定模型/Identity规则推理H600：Geometry→Image-aware→Image-shuffle，每项推理、评分后再下一项，最后统计。
6. `complete.json`保存两个决定与`production_authorized=false`。科学停止也是正常退出0，读取passed/decision，不能把退出0当提分成功。

冻结B内部门槛：部署残差R²≥.30、相对shuffle≥+.15、相对Geometry>0、高IoU(.85)anchor净增益>0、四边MAE比≤1。未过立即封存本实现，不以H600迭代。

H600门槛：ΔmAP≥+.30pp、场景CI下界>0、优于Geometry/shuffle、AP90/95无系统退化、至少3类/4个场景块正向，删最大8场景逐一仍为正。详情以JSON冻结规则为准。通过仍只支持独立验证，不生产。

## 5. 结果持久化、恢复与预算

| 路径（相对`runs/val/mmd-r26`） | 用途 |
|---|---|
| `config.json` | 原子冻结实际配置，恢复不得改变 |
| `source/<revision>/` | R26核心快照、来源manifest；历史版本保留 |
| `attempts/<唯一尝试>/` | 每子阶段stdout/stderr/process/exit_code；失败不覆盖 |
| `logs/<phase>/attempt-*/` | 外层计划任务日志与最终退出码；current_attempt指向最近一次 |
| `A/native/<stem>.pt`、`index.json` | 原生四边分布/候选映射，每图恢复；大分片默认留Windows |
| `A/associations/<stem>.json.gz` | 原始row→类内NMS→完整V10簇映射 |
| `A/diagnostic.json` | 原生分布新增信息及研究性诊断限制 |
| `A/cases/{Identity,Geometry,Distribution,Distribution-shuffle}/` | 预测、inference、score、result |
| `B/cases/{Identity,Geometry,Image-aware,Image-shuffle}/` | train、model、last、internal、内部预测及条件H600预测/评分 |
| `B/internal_gate.json` | 内部可学性准入及明确停止原因 |
| `{A,B}/statistics.json`、`decision.json` | CI、分层/对照、正式研究决定 |
| `progress.json` | 每项独立完成记录与精确exports；无需等矩阵结束 |
| `complete.json` | 全链最终决定与退出0记录 |

**普通恢复：重新Start同一个Phase run即可。** 已有train.json不训练；有internal.json不内部重验；有inference.json不重推；有result.json不重评。训练中断从last完整epoch恢复模型/optimizer/scaler；在线样本按seed+epoch+index确定，未完成epoch从边界重来并计入预算。native分片已成功不重复推理。

评分单独恢复（示例A Distribution及B Image-aware），无需CUDA/GPU mutex/Smoke：

```bash
ssh tianxuan 'pwsh -NoProfile -NonInteractive -File C:/Users/96451/projects/mmd/run_mmd_r26_windows.ps1 -Mode Start -Phase score -Arch A -Case Distribution'
ssh tianxuan 'pwsh -NoProfile -NonInteractive -File C:/Users/96451/projects/mmd/run_mmd_r26_windows.ps1 -Mode Status -Phase score'
# 前项退出后才执行下一项
ssh tianxuan 'pwsh -NoProfile -NonInteractive -File C:/Users/96451/projects/mmd/run_mmd_r26_windows.ps1 -Mode Start -Phase score -Arch B -Case Image-aware'
```

统计恢复（只对有完整四项评分的路线；B内部闸门失败时只返回内部结果）：

```bash
ssh tianxuan 'pwsh -NoProfile -NonInteractive -File C:/Users/96451/projects/mmd/run_mmd_r26_windows.ps1 -Mode Start -Phase finalize -Arch A'
ssh tianxuan 'pwsh -NoProfile -NonInteractive -File C:/Users/96451/projects/mmd/run_mmd_r26_windows.ps1 -Mode Status -Phase finalize'
# A退出后；若仅B内部统计失败，此入口先重建internal_gate
ssh tianxuan 'pwsh -NoProfile -NonInteractive -File C:/Users/96451/projects/mmd/run_mmd_r26_windows.ps1 -Mode Start -Phase finalize -Arch B'
```

随后同`run`接续会复用成功评分/统计并写最终决定；不需要Mac在线。全链未完成但本次只补内部gate时，直接重启run也会仅补缺失gate。

预算累计所有`attempts/*/process.json`的GPU阶段驻留秒数，包含失败。超12600秒终止当前GPU子进程树；CPU统计仍可单独恢复。父进程异常消失的未结算attempt按开始至当前保守计费；Claude核对实际退出时刻后记录事实修订，保留原记录，不为继续研究抹账。改变output不得被用来重置预算。

允许最小工程根因修复：路径、序列化、runtime适配、日志、确证的实现错误。新revision保留旧失败；核心变化需新Smoke，已成功训练不因评分修复而重复。若修复改变训练监督/模型语义，封存不兼容权重并报告，不能默默续训。不得根据H600结果改权重映射、k、阈值、epoch、seed或尺寸开关。

## 6. 精确SCP增量结果拉回（Mac）

优先每完成一项即拉其result/预测/权重/统计/日志。下面只取exports列出的必要文件；**不使用`scp -r`**，不拉source快照正文、原生分布库或完整特征缓存。

```bash
mkdir -p runs/val/mmd-r26
scp -q tianxuan:C:/Users/96451/projects/mmd/runs/val/mmd-r26/progress.json runs/val/mmd-r26/progress.json
/Users/hualaiwu/.conda/envs/fusion/bin/python - <<'PY'
import json, subprocess
from pathlib import Path
root=Path('runs/val/mmd-r26')
index=json.loads((root/'progress.json').read_bytes())
for name in index['exports']:
    path=Path(name)
    assert path.as_posix().startswith('runs/val/mmd-r26/') and '..' not in path.parts
    # Completed model/prediction files are immutable. Logs/JSON are refreshed for incremental progress.
    if path.exists() and path.suffix in ('.pt','.gz'):
        continue
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.pulling')
    subprocess.run(['scp','-q','tianxuan:C:/Users/96451/projects/mmd/'+path.as_posix(),str(tmp)],check=True)
    tmp.replace(path)
print('Pulled',len(index['exports']),'targeted entries from progress.json')
PY
```

若需刷新外层任务最终退出码，先在任务停止后由Windows CPU重建progress，再执行同样SCP：

```bash
ssh tianxuan 'pwsh -NoProfile -NonInteractive -Command "Set-Location C:/Users/96451/projects/mmd; & C:/Users/96451/.conda/envs/fusion/python.exe r26_pipeline.py status"'
```

调试确需单图原生分布/某个旧失败源码时，按诊断指定stem/revision另行SCP定向取件，不默认搬整库。`last.pt`仅在恢复根因需要时单独取；默认拉`model.pt`。必要文件总量以实际index为准，原生600图分布不计入常规回传。

## 7. Claude最终执行交付

提交实际环境/任务ID、CUDA Smoke、全部完成对照结果及失败/退出码、总GPU计费、A诊断与决定、B内部闸门和条件迁移状态；若止于预算或工程失败，明确“未完成/未验证”，不能写架构无效。保留V10并结束当前受限实验，不以接近零的负结果启动新权重搜索。H600正向也不免除独立验证，更不自动生成正式提交候选。
