# DEIM 配置修复、V07优先执行及R12接续

2026-11-27。正式生产基准：V06 F3+RTfull，54.2%。原R12 Job20261127-194144退出80；原RT TTA两阶段退出0，DEIM首次Smoke在第一个DataLoader构建前失败，RF Smoke未启动。全部判断读取本地原始证据，不访问SSH，不自行启动GPU。

## 根因与最小补丁

官方 `yaml_utils.load_config(file_path,cfg=dict())` 使用可变默认字典。首次载入继承YAML后，默认字典保留train/val的total_batch_size；项目修改的是YAMLConfig的deepcopy，删除total_batch_size并设置batch_size。第二次读生成配置时，官方递归merge把默认字典中的total_batch_size重新保留，得到两个键，触发官方互斥断言。

修复只在项目配置生成边界沿用官方已有键：删除batch_size，覆盖total_batch_size。当前仅单GPU，官方get_rank_batch_size转换后训练实际batch仍为profile中的2或1，验证batch1；累积、有效batch2、学习率、100轮、flat50/noaug12及其他配方均不变。不修改官方源码、不删断言、不改模型/环境/权重。

回归直接执行固定官方BaseConfig/YAMLConfig、load_config/merge_dict/merge_config和build_dataloader；原始错误在真实二次加载路径可复现，新实现的L/M/S五个profile均通过。仅把IoC末端外部数据集替换为内存CPU数据，创建实际torch DataLoader，未宣称完成真实MMD数据集/增强/CUDA验收。额外检查调度器所用公共配置、warmup、基础学习率、AMP/EMA等字段，无另一个此类配置阻断。

## 为什么不能直接Resume原Job

- 源码修复后，现有 `-Resume` 会严格拒绝原plan的旧CodeIdentity。保留该检查。
- 原Smoke在run.mkdir之后失败，Windows可能已有同名部分目录；再次无resume启动会目录冲突。
- profile固定preflight目录也保存旧effective_config.yml，新配置表示会被严格比较拒绝。

最小恢复为**新建接续Job，继承成功的两项RT TTA stage记录**，新DEIM Smoke使用新JobId的目录。原Job、stdout/stderr/exit码/原plan/stages/部分Smoke目录都不覆盖。CPU helper只归档固定preflight目录的旧配置，校验旧batch确实等于冻结配方后才rename保存；不删除它。若旧Smoke目录意外存在checkpoint，helper停止并要求保留核查，绝不绕过checkpoint身份复用。

`r12_deim_recover.py`专用于这次初始DataLoader故障：核对原exit80、准确traceback、子进程CleanupOk且活动子进程0、两项RT原始退出0、H600基准parity、源文件hash、原始视图候选及融合预测hash。通过后为新Job写当前CodeIdentity、只继承RT collect/score两项成功记录，其他CPU/Smoke阶段按修复后的源码重新验收。原RT目录仍作为不可改写的证据来源，不复制/再推理/再评分。恢复helper不调用CUDA或计划任务。

## 统一Mac增量推送

```zsh
zsh r12_resume_v07_push.zsh
```

脚本包含本次DEIM补丁/helper/两项测试、V07实现/统计/启动器/测试及两份执行文档。不会上传环境、Torch、权重、数据或重复历史候选。先推送，再在Windows生成接续Job身份，之后不要修改这些执行源码。

## Windows CPU检查与接续计划准备

在 `C:\Users\96451\projects\mmd`，使用现有已完成部署的DEIM环境：

```powershell
& .\.r11-envs\deim\Scripts\python.exe -m unittest discover -s tests -p 'test_r12_deim_*.py' -v
& C:\Users\96451\.conda\envs\fusion\python.exe -m unittest discover -s tests -p test_r12_v07_submission.py -v
$tokens=$null; $errors=$null
[Management.Automation.Language.Parser]::ParseFile((Resolve-Path .\run_mmd_r12_v07_windows.ps1),[ref]$tokens,[ref]$errors) | Out-Null
if ($errors.Count) { throw ($errors | Out-String) }

$resumeR12 = Get-Date -Format 'yyyyMMdd-HHmmss'
& .\.r11-envs\deim\Scripts\python.exe .\r12_deim_recover.py --source-job 20261127-194144 --new-job $resumeR12
if ($LASTEXITCODE -ne 0) { throw 'R12 recovery preparation failed; do not launch V07 handoff' }
Get-Content "runs/val/mmd-r12-jobs/job-$resumeR12/recovery.json"
```

helper会在Windows实际检查旧Smoke是否有checkpoint，并保留/归档旧preflight配置。本地Mac仅有Job证据目录，不能凭此证明Windows的训练run目录物理上不存在。准备的新Job状态为prepared，未启动训练。

## 优先手动启动V07，成功后自动接续R12

`$testZip`填V06使用的官方Test1000原ZIP路径，其他候选/模型路径沿用V06/R10注册位置；缺失即失败，不重新推理旧路。

```powershell
$testZip = 'C:\实际路径\Test1000.zip'
$v07 = Get-Date -Format 'yyyyMMdd-HHmmss'
pwsh -NoProfile -File .\run_mmd_r12_v07_windows.ps1 -Mode Start -JobId $v07 -TestZip $testZip -ResumeR12JobId $resumeR12
```

不要另行启动接续R12。V07只新增RTfull1280 Test1000推理；保留F3全部成员/权重及RTfull1024候选，两RT分别NMS.70，各权重2。自动融合、打包、独立逐图回放校验、项目版本打包全部成功后，先释放共享GPU锁，再自动调度：

```powershell
# 这是V07成功后启动器自动执行的动作，不应与V07并行手动运行。
pwsh -NoProfile -File .\run_mmd_r12_windows.ps1 -Mode Queue -JobId $resumeR12 -Resume
```

R12接续时跳过原成功RT collect/score，重新进行必要的CPU检查和DEIM/RF Smoke准入，然后继续DEIM正式→导出/评分→RF正式→导出/评分→联合CPU评估；不改变既有准入机制。20小时不是强制终止上限。V07线上提交/成绩不作为接续条件；V07失败或handoff失败会保留原始日志并明确非零，不伪造恢复成功。

## 实时监控与材料拉回

```powershell
pwsh -NoProfile -File .\run_mmd_r12_v07_windows.ps1 -Mode Status -JobId $v07
# V07成功后出现handoff记录：
Get-Content "runs/val/mmd-r12-v07-jobs/job-$v07/r12-resume.json" -ErrorAction SilentlyContinue
pwsh -NoProfile -File .\run_mmd_r12_windows.ps1 -Mode Status -JobId $resumeR12
Get-Content "runs/val/mmd-r12-jobs/job-$resumeR12/stages.json"
```

不流式播放Ultralytics进度条；各阶段完整stdout/stderr/exit_code/process在Job子目录。需要定位当前训练进展时读取当前stage下最近的stdout文件，不停止任务。

Mac拉回V07实际Job（GPU任务完成后）：

```zsh
v07=实际V07JobId
mkdir -p runs/val/mmd-r12-v07-jobs
scp -r "tianxuan:C:/Users/96451/projects/mmd/runs/val/mmd-r12-v07-jobs/job-$v07" runs/val/mmd-r12-v07-jobs/
```

正式预测包是 `job-<V07JobId>/V07/results.zip`，代码包 `V07/project_version.zip`，保留 `submission_manifest.json`、`independent_audit.json`和全部原始日志。用户人工提交，程序不自动上传平台。R12接续完整证据另按实际新JobId拉回，原194144证据继续保留。

## 已验证与待验证

本地相关联合回归14项通过（其中DEIM配置/恢复专项5项、V07专项4项）；真实官方YAML合并覆盖全部五个profile、两类loader和重复实例化。V07专项4项CPU通过，依赖闭包314文件核对通过。Python编译和git diff --check通过。Windows PowerShell语法/调度/CUDA未在本机执行；Test1000新增候选与正式材料尚未生成。

本地真实RT TTA：mAP +.343818796pp，95%场景配对区间[-.135963436,+.877461548]pp，正增益重采样比例94.5%；AP75 +1.054164562pp，AP90 -.221982112pp。统计不是95%显著结论，不保证从RT1400到RTfull的线上迁移增益。细节及原始输出索引见 `MMD_R12_V07_execution.md`。
