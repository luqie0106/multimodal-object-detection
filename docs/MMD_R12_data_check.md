# R12 DEIM真实CPU数据路径验收

验收进程在导入Torch前设置CUDA_VISIBLE_DEVICES=-1，子进程继承；不影响任何独立训练进程。

本入口只使用已部署的DEIM环境和真实Train1400/H600数据，不安装包，不构建模型，不初始化CUDA。它通过现有runtime验证固定官方源码身份，使用修复后的原config、原Dataset/Transform/Collate和生产worker初始化器。输出目录必须新建，保留失败输出，不覆盖历史Job。

## 验收内容

- 实际训练样本读取，冻结增强链中的全部操作实际执行；记录forward/transform/make_params调用。
- 根据冻结配置推导边界epoch：0、3、4、49、50、87、88、99（实际值从policy、flat_epoch、no_aug_epoch推导）。
- 仅在官方Compose的Mosaic概率抽样点、官方collate的MixUp抽样点指定0/1测试draw，确定性覆盖on/off及四种组合。没有修改任何概率、sampler参数或训练配方，其他随机数保持真实路径。
- 通过最多16个预先固定seed，覆盖RandomIoUCrop的非空实际make_params（不是只有“操作被调用”）。未覆盖会明确失败，不无限重试。
- batch collate与MixUp实际目标合并数量、ratio检查。
- 验证样本实际读取。训练box契约是归一化cxcywh，验证box契约是resize后pixel XYXY；不能误要求验证框也已归一化。
- 最后撤销全部观察wrapper，使用原num_workers=2生产DataLoader，以spawn启动真实worker，分别迭代train/val各2个batch。记录实际worker PID；两个loader顺序执行，避免同时保留4个worker。
- RGB float32张量、固定分辨率、有限值、0..1、bbox float32/正面积/边界、int64类别0..11、bbox/labels及MixUp字段对齐，area元数据有限且非负。官方Sanitize默认不保证area随被过滤框同步，故不捏造area长度等式。

父进程的定向分支测试不是替代Windows多进程测试；两者都必须成功。真实训练继续使用未改动的随机概率。本地仅编译通过，当前Mac环境不具备目标Torch/torchvision、DEIM依赖和真实训练数据，**没有声称本机完成实际数据验收**。

## Windows手动CPU验收

先推送兼容性补丁、`r12_deim_data_check.py`及worker初始化器。在项目根目录执行：

```powershell
$check = "runs/val/r12-deim-data-check-$(Get-Date -Format yyyyMMdd-HHmmss)"
New-Item -ItemType Directory $check | Out-Null
$out = "$check/data"
& .\.r11-envs\deim\Scripts\python.exe .\r12_deim_data_check.py --profile L-1024-b2 --output $out `
  1> "$check/stdout.log" 2> "$check/stderr.log"
$checkExit = $LASTEXITCODE
Set-Content "$check/exit_code.txt" $checkExit -Encoding ascii
"CPU data check exit: $checkExit; logs: $check"
```

只有exit0、`data/report.json`的passed=true且CUDA_initialized=false才算实际数据路径通过。失败的stdout/stderr、生成的effective_config.yml及退出码保留，不能只看“DataLoader已构建”。之后再单独手动启动CUDA epoch/save/resume/export Smoke。

`report.json`保留版本、profile、冻结配方/数据manifest/effective config/入口源码哈希、实际增强调用、边界case、实际训练/验证image ID、worker PID及读取batch。该入口不会停止、启动或修改任何GPU任务。
