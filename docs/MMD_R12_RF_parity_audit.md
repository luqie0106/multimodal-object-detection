# RF Final EMA 原生验证与导出一致性审查（2026-11-28）

结论：暂停用 39.0380% 判断 RF 的模型能力、融合价值或架构去留。已确认原生验证与 collect 的输入变换契约不同；尚未经同图 CUDA 证明它解释了全部 13.0407 pp。统一评分器未改，历史结果、候选及 Windows 当前队列未改。

## 已核对的证据

- 原始候选：`runs/val/mmd-r12-jobs/job-20261128-201216/rf-candidates/`；600 图、175195 行。
- 缓存 SHA256：`3ba07edcd40f3afb9effd5c0b2e1a529e477b45a14328f21ebed06b09b2b2702`。
- Final checkpoint SHA256：`ba464af687a5f6738c31817462f98e9d407ac4db3390b416a22be0232d313896`。
- report 与 collect 源码表明：100 轮 `last.ckpt`，抽取 callback `average_model_state_dict` 的 `module.model.*`，strict 加载到检测器；并非直接使用 last 的普通权重。当前 Mac 无该 checkpoint，不能在本机逐张量验证实际内存状态。
- 本机 RF 源码快照的全部 11 项固定源码哈希通过。训练 stdout 最后一次验证明确显示 Epoch 100/100 EMA mAP≈0.5208、AP50≈0.7944、AP75≈0.5313；52.0787% 的精确值沿用已提供记录，日志表格仅显示四位小数。
- 本机无 RF 安装环境、RF 原始 RGB 验证集及训练 checkpoint，不能声称完成原生 CUDA 重演。GT 来自已用于本次 Mac 评分的 `runs/data/r11-ir-uint8/Train2000/labels`。

## 最早已确认的契约差异

| 阶段 | 原生验证 | 当前 collect / Best collect | 判断 |
|---|---|---|---|
| 模型状态 | EMA 检测器，验证混合精度 | Final 显式加载 EMA；Best 官方 best EMA；FP32 | 源码支持状态选择正确；实机需逐张量核对配置与加载 |
| 图像形状 | `square_resize_div_64=false`；短边 1024、长边上限 1333，collate 按32补齐 | `predict(image)` 默认1024×1024 | **确定不一致**；训练日志确认实际非 square builder |
| 数据尺寸 | H600 全部16:9；551张1920×1080、49张640×360 | 同一图像 | 非个别异常尺寸；native 实际补齐后的形状由对照 hook 记录 |
| 像素变换 | 官方 dataset 的变换、JPEG decode/draft、归一化与 padding mask | 官方 predict 的 RGB 输入变换，默认 antialias=false | 抗锯齿取决于训练实际 backend，不能仅凭源码假定它是主因 |
| 头部与类别 | 12前景+保留槽12；固定0..11类别 | 检查 class_names，丢弃槽12，不做类别平移 | 未见类别错位证据；实机记录 dataset categories、class_names、原始类别计数 |
| top-k | shared PostProcess：对全部 query×class 的 sigmoid 做top300 | predict 使用相同模型 postprocessor；阈值0，无NMS | 不应改成softmax或每query argmax；需实机保存原始logits和post结果核对 |
| 坐标 | normalized cxcywh→像素xyxy；按原图H/W恢复；官方PostProcess已clip | 同样按原图归一化；恢复脚本再clip、丢零面积 | 第二次clip应幂等；旧失败的边界检查也拒绝零面积框，不能据此认定坐标溢出 |
| 指标 | 原生 COCO；eval_max_dets=100 | 比赛全图100、conf>.001、严格recall采样 | 有真实差异，但现有候选回放不支持13pp全由此产生 |

源码定位：`mmd_r12_rfdetr.json`；`r12_rfdetr.py::fit/collect`；`r12_rf_export_recovery.py::collect/convert_detections`；固定快照 `runs/val/mmd-r12-source-audit/src/rfdetr/{datasets/coco.py,training/module_data.py,training/module_model.py,models/postprocess.py,detr.py}`。

## 已完成的候选与GT回放

完整原始输出：`runs/val/r12-rf-parity-offline-20261128-v2/audit.json`。未做NMS、融合、置信度搜索或调参。

| 诊断 | 结果 |
|---|---:|
| 比赛评分精确复现 | 39.0379540616% |
| 同候选：inclusive recall采样、全图100 | 39.1853257683% |
| 同候选：inclusive recall采样、每类100 | 39.1604191916% |
| GT 数量 | 4028 |
| 同类别 oracle 覆盖 IoU≥.50：原始 / 全图100 | 83.7140% / 81.2810% |
| 同类别 oracle 覆盖 IoU≥.75：原始 / 全图100 | 44.7368% / 44.1410% |
| 同类别 oracle 覆盖 IoU≥.90：原始 / 全图100 | 9.9305% / 9.7815% |
| 同类别 oracle 覆盖 IoU≥.95：原始 / 全图100 | 2.1351% / 2.0606% |
| 跨类别共用的精确几何重复行数（超出唯一几何） | 120688 |
| 同类别精确几何重复行数 | 0 |
| 触及图像边界行数 | 11118（6.35%） |
| confidence中位数 / 90%分位 | .004039 / .017847 |
| conf>.1 / conf>.5 | 5238 / 3515 |

inclusive AP是普通非crowd GT下的对照实现，**不是**已完成官方COCO回放；未模拟ignore、crowd或面积分组。类别映射仍以原生dataset实机结果为准。原始/全图100覆盖是按GT计数的诊断，不是宏平均AP，不应直接与AP90作大小比较。

175195行并非175195个独立query：同一query被多个类别选中可以产生完全相同几何，跨类重复符合query-class top-k；没有证据支持因此擅自加NMS。高置信度中心4×4分布已保存到JSON，未见仅聚在单一角落的塌缩；该分布不能证明坐标正确。

原始候选是clip之后的结果，无法反推被丢弃的4805行究竟是保留槽还是退化框，也不能量化clip前位移。新对照保存pre-clip坐标、类别、置信度、raw logits/boxes与丢弃计数，避免猜测。

## 最小可证伪 CUDA 对照

新增 `r12_rf_parity_audit.py cuda`；默认官方loader顺序前6图，不按结果挑图。固定同一个Final EMA、模型配置、top300、原图尺寸、无NMS，不改训练与生产实现。

1. 逐张量验证已加载检测器等于checkpoint EMA；核对关键配置，记录全部配置差异。
2. 复用官方 `RFDETRDataModule` 验证loader和collate；使用与 `validation_step` 检测任务相同的 `model(samples) → postprocess(outputs,orig_size)`，分别FP32与原生fp16 autocast。
3. 同图调用现有 `predict(threshold=0)`，对照已有Final缓存；forward hook记录真正进入检测器的输入形状、哈希、mask、原始logits和boxes。
4. 保存postprocess前后及clip前坐标，记录保留槽、零面积与clip改动数量；相同候选分别跑比赛评分和实际 `pycocotools.COCOeval`。
5. 少量图只用于定位首次差异。若native路径明显恢复高IoU覆盖且predict重现旧缓存，再跑一次`--limit 600`确认原生AMP能否重现52.0787%、比赛评分恢复多少。没有这一结果前，不把全部差距归为resize，也不直接修改生产导出。

终止条件：六图能明确定位首个分歧便结束探索，进入一次H600确认；六图若不能区分，只扩到H600同配置重演，禁止添加参数网格。若native AMP也无法复现，应检查实际EMA/validation状态和原生callback路径，不能继续以resize作既定根因。

## Best EMA 安全处置

**2026-11-28 实机补充：** V08 与 Best 已成功交付；旧六图等待路径已修复为 `runs/val/mmd-r12-score-recovery/job-20261128-202110/exit_code.txt`。增强六图证据、CPU 恢复和一次 H600 原生确认均已执行，见 [交付与恢复实录](MMD_20261128_V08_delivery_RF_recovery.md)。Final epoch100 原生 mAP=52.0786643%，精确复现训练记录；同候选比赛 mAP=51.9495616%。下文为原始设计记录，实际证据以实录及其原始路径为准。

Best 和Final均调用同一 `model.predict(image,threshold=0)`，因此存在相同输入契约差异。**当前Best结果应暂标为“predict路径结果，原生一致性待验”，不能据此淘汰Best/RF。** 不需删除候选或中止训练；本次未停止、修改、替换任何当前队列文件。验证后如需补导出，用新目录和独立作业保留原记录。

新增启动器只创建独立计划任务，等待V08及Best `20261128-202110` 的退出码文件，再取得既有GPU互斥锁；不触碰其运行状态。它不要求前作业成功，故不会因旧作业失败永久等候（退出码文件未产生时仍等待）。stdout/stderr分别直写；结果目录与logs分离。

Mac 增量推送（不含正在执行的导出器/V08文件）：

```zsh
python3 sync_windows.py push \
  --file r12_rf_parity_audit.py \
  --file run_mmd_r12_rf_parity_windows.ps1
```

Windows PowerShell 7（只登记对照；自动等当前两任务退出；SSH断线后继续）：

```powershell
Set-Location C:\Users\96451\projects\mmd
$rfParityId = Get-Date -Format 'yyyyMMdd-HHmmss'
./run_mmd_r12_rf_parity_windows.ps1 -Mode Start -JobId $rfParityId -Limit 6 -Weights final
# 记下返回的JobId，下次查询使用同一值
./run_mmd_r12_rf_parity_windows.ps1 -Mode Status -JobId $rfParityId
```

Mac 拉回（把占位值替换为登记时返回的JobId）：

```zsh
python3 sync_windows.py pull \
  --file runs/val/mmd-r12-rf-parity/job-JOB_ID/status.json \
  --file runs/val/mmd-r12-rf-parity/job-JOB_ID/exit_code.txt \
  --file runs/val/mmd-r12-rf-parity/job-JOB_ID/logs/stdout.log \
  --file runs/val/mmd-r12-rf-parity/job-JOB_ID/logs/stderr.log \
  --file runs/val/mmd-r12-rf-parity/job-JOB_ID/logs/process.json \
  --file runs/val/mmd-r12-rf-parity/job-JOB_ID/result/audit.json \
  --file runs/val/mmd-r12-rf-parity/job-JOB_ID/result/native_fp32.json.gz \
  --file runs/val/mmd-r12-rf-parity/job-JOB_ID/result/native_amp.json.gz \
  --file runs/val/mmd-r12-rf-parity/job-JOB_ID/result/predict_default.json.gz
```

`audit.json`含逐图输入、输出、coverage与两套指标。`*-raw.pt`/`*-post.pt`保存逐阶段张量，若需要取回它们应显式`--file`，以上增量拉回命令不包含.pt。全部路径都在独立审查目录内；不对Test1000操作。

针对性验证：7项Python测试通过（覆盖class-aware GT coverage、AP端点差异、perclass/global预算区分和现有clip契约）；Python编译通过。Mac无pwsh及RF/CUDA环境，启动器和CUDA分支尚未实机验收，不能报告通过。
