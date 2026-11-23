# R0-A / BT1-A 七通道比赛口径评分

## 执行状态

**启动器已准备，待用户推送及执行。** BT1-A 的比赛分数、逐图预测、Windows 进程退出码与日志均待获取。

## 已核对的输入与参数

| 项目 | 核对结果 |
| --- | --- |
| BT1-A 权重 | `runs/rgbdt/bt1-rgbdt-yolo11s-1024-b4-60ep/weights/best.pt`，本地 SHA256 为 `d83f2c95df6ef35e4a40a8a73cc33e13e23651ed7d8818f0e6e11b47162de2bf` |
| 固定验证清单 | `.e02-split/multimodal_val_30.txt`，600 个不同 stem，SHA256 为 `eff91a912bd953f812860ab6747b2c83f575b08ac9cb68e9f9a83ef32db771aa` |
| 数据定位 | Windows 仓库下 `datasets/Train2000`，评估入口将清单重定位到 `visible`，同名配对读取 `infrared` 和 `depth`，按 stem 读取 `labels` |
| 七通道路径 | `make_results_zip.py` 按 checkpoint 的 `channels=7` 传路径列表，分派 `Load3ModalImages`。推理使用共享解码函数，保留 `B,G,R,IR-B,IR-G,IR-R,Depth` 并除以 255 |
| 评分参数 | 单模型，1024、batch 1、FP32、rect、conf .001、类别感知 single-label NMS，IoU .70，NMS 后最多收集 1,000 个候选，`--cap 0` 按总置信度最终取每图前 100，关闭 TTA |
| 输出 | `runs/val/wave0/zip-bt1a/results.zip` 与 `score.json`。运行日志和进程退出码放在相邻的 `zip-bt1a-logs/`，因为评分入口自行创建输出目录 |

代码依据为 [评分入口](../make_results_zip.py#L15)、[共享解码](../ultralytics/data/multimodal.py#L9)、[七通道分派](../ultralytics/data/build.py#L425)、[推理参数](../e06_inference_eval.py#L21) 和 [框筛选](../postproc_eval.py#L58)。BT1-B 的 score.json 只记录分数，本次按任务指定的协议准备 BT1-A 命令。

## 推送、执行与取回

先在 Mac 仓库根目录只推送 [PowerShell 启动器](../run_bt1a_score_windows.ps1)。

```bash
python3 sync_windows.py push --file run_bt1a_score_windows.ps1
```

在天选 PowerShell 中执行。启动器使用现有的 `C:\anaconda3\Library\bin\conda.bat` 和 `fusion` 环境。

```powershell
Set-Location 'C:\Users\96451\projects\mmd'
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\run_bt1a_score_windows.ps1
```

可在天选的另一个 PowerShell 窗口查看进度。

```powershell
Get-Content 'C:\Users\96451\projects\mmd\runs\val\wave0\zip-bt1a-logs\stdout.log' -Tail 20 -Wait
```

评分结束后，在 Mac 仓库根目录取回结果。

```bash
python3 sync_windows.py pull \
  --file runs/val/wave0/zip-bt1a/score.json \
  --file runs/val/wave0/zip-bt1a/results.zip \
  --file runs/val/wave0/zip-bt1a-logs/stdout.log \
  --file runs/val/wave0/zip-bt1a-logs/stderr.log \
  --file runs/val/wave0/zip-bt1a-logs/exit_code.txt
```

完成后的验收依据为退出码 0、stdout 有 `600/600` 和 `600 files`、stderr 无运行错误、zip 可读取且含与固定清单一一对应的 600 个 TXT，每个文件最多 100 框。score.json 应有 10 个 IoU 阈值和 12 个类别，且各级均值与总体分数一致。这些检查目前尚未执行。

## 比赛口径对比

BT1-B A/B 对照的基线来自已有 [score.json](../runs/val/wave0/zip-bt1b/score.json)。已核对其 12 类和 10 个阈值的 AP 聚合。表内单位为百分比，完成后用百分点报告 A−B。

| 指标 | BT1-A RGBDT | BT1-B RGB | A−B |
| --- | ---: | ---: | ---: |
| mAP50–95 | 待测 | 42.3925% | 待计算 |
| mAP50 | 待测 | 68.5188% | 待计算 |
| AP75 | 待测 | 43.0527% | 待计算 |

| 类别 | BT1-A AP50–95 | BT1-B AP50–95 | A−B |
| --- | ---: | ---: | ---: |
| person | 待测 | 44.1216% | 待计算 |
| boat | 待测 | 40.0904% | 待计算 |
| animal | 待测 | 48.2369% | 待计算 |
| seat | 待测 | 63.1896% | 待计算 |
| sign | 待测 | 34.3350% | 待计算 |
| bicycle | 待测 | 36.5402% | 待计算 |
| car | 待测 | 44.2985% | 待计算 |
| ball | 待测 | 16.6154% | 待计算 |
| light | 待测 | 42.0758% | 待计算 |
| garbage can | 待测 | 39.0217% | 待计算 |
| uav | 待测 | 51.0113% | 待计算 |
| tricycle | 待测 | 49.1736% | 待计算 |

原生训练验证的 mAP50–95 峰值为 BT1-A 43.325%（E60）和 BT1-B 43.525%（E55），来源是各自的训练 `results.csv`。比赛比较表使用独立比赛评分入口产出的分数。

本次完成了只读核查、启动器和运行说明。未启动训练、未重新评分 BT1-B，也未执行集成或修改评分实现。
