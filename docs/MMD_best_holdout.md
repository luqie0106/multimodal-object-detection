# MMD 当前最佳本地留出版本

2026-11-23 固化。参考版本为 **Windows CUDA 六成员 WBF**。600 张来自 Train2000 的留出集，mAP50–95 **46.8626%**。AP50 / AP75 / AP90 / AP95 为 **72.3712 / 49.0228 / 15.2956 / 4.2994%**。该版本用于本地对照。Mac CPU 新算 A flip、其余复用 Windows 候选的记录为 46.8634%，单独保存。

## 权重和成员顺序

| 权重 | 仓库相对路径 | 本地文件 SHA-256 |
|---|---|---|
| A | `runs/rgbdt/bt1-rgbdt-yolo11s-1024-b4-60ep/weights/best.pt` | `d83f2c95df6ef35e4a40a8a73cc33e13e23651ed7d8818f0e6e11b47162de2bf` |
| B | `runs/rgbdt/bt1-rgb-yolo11s-1024-b4-60ep/weights/best.pt` | `537cb7cd3f2e786ef1eceaa06fe2a1076c13911f0f428c9db006a72f5e50369d` |

| 顺序 | 成员 | 权重和模态 | imgsz | 变换 |
|---:|---|---|---:|---|
| 1 | a1024 | A，RGB+IR+Depth | 1024 | 原图 |
| 2 | b1024 | B，RGB | 1024 | 原图 |
| 3 | a1152 | A，RGB+IR+Depth | 1152 | 原图 |
| 4 | b1152 | B，RGB | 1152 | 原图 |
| 5 | b1024_flip | B，RGB | 1024 | 水平翻转 |
| 6 | a1024_flip | A，RGB+IR+Depth | 1024 | 水平翻转 |

顺序来自 `runs/val/bt1-followups/tta/comparison.json` 的 `config`，前五位的模型、尺度及 flip 来自 `runs/val/bt1ab-candidate-eval/comparison.json`，第六位来自同一 TTA 目录的 `a1024_flip.json.gz` 元数据。历史运行未写入 checkpoint 内容哈希，上表为当前本地副本实测。A、B 预训练来源与哈希见各自 `provenance.json`。

## 固定推理和产物

- 逐图片、`batch=1 rect=True half=False conf=0.001 iou=0.70 max_det=1000 agnostic_nms=False augment=False`。A 加载 visible/infrared/depth 同名文件并使用当前七通道处理，顺序为 BGR、IR 三通道、Depth。B 使用常规三通道 RGB 预处理。Depth 现有 8 位转换及 resize 保持固定。
- 翻转成员在 letterbox 前对完整输入做水平镜像。NMS 后先按原图分辨率去 padding、还原尺度，再将原图坐标按 `x1'=W-x2, x2'=W-x1` 回映射。使用原图归一化坐标做 WBF。
- 类内 WBF，IoU **0.75**，各权重 **1**，`skip_box_thr=0.001`，库默认 `conf_type=avg, allows_overflow=False`，xyxy 裁至 [0,1]。融合后过滤合法框和严格大于 float32 0.001 的分数，全图按分数取 100，`cap=0`。TXT 写 8 位小数，空图有空文件，ZIP 顶层为同名 TXT。
- Windows 评分 `runs/val/bt1-followups/tta/comparison.json`，SHA-256 `819e4c8b83ce711551d1b849d02c4bc0575575b205fe001221026eacee552d35`。日志 `runs/val/bt1-followups-logs/tta.{stdout.log,stderr.log,exit_code.txt}`，退出 0。Windows 原评分 ZIP 在该输出目录应为 `six_plus_a_flip.zip`，本地有 CPU 变体 ZIP。不要混淆两者。
- `.e02-split/multimodal_val_30.txt` 本地 600 行清单 SHA-256 `eff91a912bd953f812860ab6747b2c83f575b08ac9cb68e9f9a83ef32db771aa`，与评分记录一致。文件为清单原始字节哈希，标签和图像内容另需校验。Windows 前五候选 gzip SHA-256 `827aab1abe48e7fef5bf55676499b93f1e9377b81a73ac88f8ea224ec947741f`，A flip gzip SHA-256 `b6e65a87d07f1f5c0e08e027d5fc9f6de0576dab3ca0df79b8923cbefb7952e4`。
- 历史运行 JSON 没有记录 Git SHA。审计起点是 `2d3b929e167f2cf8ccd22c8d8a79975eb1ee8483` 加当时的工作区文件；该 SHA 单独不足以代表运行代码。复现入口版本可用 `git log -1 --format=%H -- docs/MMD_best_holdout.md` 定位本记录所在提交。

## Windows Test1000 命令

在天选仓库根目录执行。准备本页两份权重、仓库内 Ultralytics fork、`fusion` 环境及三个同名模态目录。先检查权重哈希，输出目录选择全新路径。按仓库约定用分离日志执行；以下是前台版本，SSH 断开后持续运行时使用现有计划任务模式封装同一命令。正式压缩包名按项目已记录的 Notebook 文字用 `results.zip`。PDF 第 7 页出现 `resuls.zip` 拼写，上传前以当前平台提示为准。

```powershell
conda activate fusion
New-Item -ItemType Directory -Force runs/submit | Out-Null
$A = 'runs/rgbdt/bt1-rgbdt-yolo11s-1024-b4-60ep/weights/best.pt'
$B = 'runs/rgbdt/bt1-rgb-yolo11s-1024-b4-60ep/weights/best.pt'
$Out = 'runs/submit/bt1ab-six-test1000'
python -B -u make_results_zip.py `
  --model "${A}:1024" --model "${B}:1024" `
  --model "${A}:1152" --model "${B}:1152" `
  --model "${B}:1024:hflip" --model "${A}:1024:hflip" `
  --test-dir datasets/Test1000/visible --output $Out --wbf-iou 0.75 --cap 0 --device 0 `
  1> "${Out}.stdout.log" 2> "${Out}.stderr.log"
$code = $LASTEXITCODE
Set-Content "${Out}.exit_code.txt" $code
Write-Output "Exit code $code"
```

先确保日志父目录 `runs/submit` 存在，`$Out` 由程序创建。结果为 `$Out/results.zip`。如需复跑正式本地对照，改用 `--val-list .e02-split/multimodal_val_30.txt --dataset datasets/Train2000` 替代 `--test-dir`，另指定新的输出目录。历史缓存基准可参照 `run_bt1ab_candidate_eval_windows.ps1` 和 `run_bt1_followups_windows.ps1` 的 TTA 阶段。目前已核实历史评分和配置、当前权重文件、清单与缓存哈希。当前 Mac 缺原始数据，BT1 Windows 训练日志记录 Ultralytics 8.4.21、Python 3.10.20、Torch 2.12.0.dev20260408+cu128 和 RTX 5050 Laptop 8124 MiB。Windows TTA 环境的完整依赖锁和历史逐文件输入哈希未归档；干净环境中的端到端同分与提交平台接收仍待核验。现有本地 replay 环境测得 Python 3.10.20、Torch 2.1.2、Torchvision 0.16.2、OpenCV 4.10.0、ensemble-boxes 1.0.11，版本只代表本次检查使用的 Mac 环境。预训练许可仍需主办方明确。
