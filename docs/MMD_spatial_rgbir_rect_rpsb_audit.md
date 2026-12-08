# 空间输入与 RPSB 训练准入审计

日期：2026-12-07。范围是矩形输入的 C4 工程路径、RPSB-minimal 真实数据/loss 准入准备，以及对 R47 RPSB 合成 CPU 回执的更正。所有模型权重、数据和推理任务均在天选 Linux；本地只做源码编辑与静态语法检查。

## 矩形输入：C4 静态准入

C4 是 R43 冻结的 DEIM-D-FINE-X / HGNetv2-B5 Final100 EMA，当前正式输入约定是 RGB、unit-range、FP32、直接缩放到 1024²、top300。配置和权重在天选：`runs/incoming/r43-c4/train/effective_config.yml`、`runs/incoming/r43-c4/train/epoch100.pth`。权重 SHA256 为 `ce9127da2f044c1d6c0602391f1267d1abe604c5b0be99f141c9cb838175d12c`；R43 收到的 H600 C4 候选缓存为 `runs/incoming/r43-c4/endpoint/candidates.json.gz`，600 张、SHA256 `875e5e7a9f569e150c9606fedb6a87e922781157d28b7b8150b2d7eb4d183e08`。对应冻结来源见 `research/r43_production/recipes.json` 和 `docs/MMD_R43_C4_receipt_and_fusion.md`。

实际 C4 源码在 `runs/ops/r43-production/source/DEIM/engine/deim/`。`HybridEncoder` 的正弦位置缓存从 `eval_spatial_size[1] // stride` 和 `[0] // stride` 构建，即 `[H,W]` 语义；`DFINETransformer._generate_anchors()` 同样将配置读作 `eval_h, eval_w`。`_get_decoder_input()` 在 eval 且 cache 有效时使用注册的 `anchors/valid_mask`，设 `eval_spatial_size=None` 时则按实际 `spatial_shapes` 动态生成。C4 backbone/FPN 需要保持 stride8/16/32 的整除关系。1344×768 两边都可被32整除，查询候选数仍远高于300。

发现一项实际形状问题：固定源码的 `build_2d_sincos_position_embedding(w,h)` 对 `arange(w), arange(h)` 使用 `meshgrid(indexing='ij')`，输出 `(W,H)` 网格再展平；HybridEncoder 的特征则从 `(H,W)` 按 H-major flatten。正方形时长度相同且是已训练合同，矩形时虽 token 数相等，位置次序却与特征 flatten 不一致。实验入口只在当前 Python 进程内用 `(H,W)` row-major 网格重建位置张量，并保持正方形原坐标通道约定；在任何矩形前向前，它先对比 1024² 的原位置缓存并要求逐元素相等，再要求同一 C4 checkpoint、同一 CPU 后端的原始平方输出与适配后平方输出逐行完全相等。它不改生产 loader、模型源文件、权重或冻结 config。

目标输入为 `[H,W]=[768,1344]`，共1,032,192像素，比1024²少1.5625%。特征 H×W 预期分别为 stride8 `[96,168]`、stride16 `[48,84]`、stride32 `[24,42]`，合计21,168 anchors。固定测试列表取签名 H600 manifest 的16个等距索引；图片原始分辨率按文件实际读取并记录，包含非1920×1080输入，统一 resize 到正方形或目标矩形。正方形 CPU 输出同时对照历史 GPU H600缓存，但此项明确是跨设备数值差异诊断，不代替同后端基准复现。

实验入口是 [`research/spatial_rect/cpu_admission.py`](../research/spatial_rect/cpu_admission.py)，限时与内存守护均在代码中；启动脚本 [`launch_tx.sh`](../research/spatial_rect/launch_tx.sh) 使用天选 `.r45-envs/ltdetr/bin/python` 原路径（保留venv软链接）、CPU7、nice19、ionice idle、数值库单线程，将日志写至 `runs/ops/spatial-rect-c4-fixed16-20261207/`，结构化结果写入其 `results/` 子目录。计划通过 user-systemd transient unit 限制 MemoryMax=3GiB、CPUQuota=100%。Python守护在 RSS>3GiB、主机 MemAvailable<3.5GiB、R45最近8步更新中位数高于起始基线105%、R45离开train阶段或总时长超过25分钟时以75退出。R47在CPU6运行期间与该实验并行需保持合计不超过2个CPU线程及5GiB RSS。

**当前状态：矩形CPU16图 attempt05 已由天选 user-systemd 后台服务启动。** unit 为 `mmd-spatial-rect-c4-fixed16-20261207-attempt05.service`；启动时 CPU6、nice19、ionice idle、单线程，MemoryMax 3GiB、CPUQuota 100%。已生成 `runs/ops/spatial-rect-c4-fixed16-20261207/attempt-05/results/launch.json` 和同后端平方原模型首图候选 `square_source.json.gz`；首次状态读取时 unit 为 active/running，square adapter 和16张 rectangle仍在执行，`exit_code.txt`/最终 receipt 尚未生成。需由主Agent稍后检查systemd unit及`results/receipt.json`、`exit_code.txt`，结果以这些回执为准。

启动前做了不导入torch/CUDA的守护 smoke，实测识别到5个R45训练进程；最近8次 update median 30.092秒（sample step5802），MemAvailable 9,104,072KiB，当前探针自身RSS 19,264KiB。实际启动回执的 R45基准为step5804、median30.083秒。探针任一 host memory、R45吞吐或stage guard超限都会对自身服务exit75，不触碰R45。

前三次有限启动尝试均保留在天选attempt目录：attempt01因`faster_coco_eval` eager import缺失在模型前退出1；attempt02补入现有pycocotools只读alias后，发现可选`calflops` profiler导入缺失，模型前退出1；attempt03加入对未调用profiler/VOC parser的fail-fast进程stub后，暴露守护线程漏定义`active_r45_train`，unit停止于模型初始化阶段；attempt04修复守护后执行了16张原始1024² CPU前向，但代码随后错误要求已加载square decoder anchors与重建anchors逐bit相同，因assert失败退出1，未写入完整预测/评估结果。attempt05保留冻结square decoder buffers，只重建encoder position并用一张固定图要求source与adapter输出精确一致，之后才重建rectangle anchors。不得把attempt04中未落盘的中间前向算作已验证结果。

后续读取命令：`ssh tx 'systemctl --user show mmd-spatial-rect-c4-fixed16-20261207-attempt05.service -p ActiveState -p SubState -p ExecMainStatus; cat /home/luqie/projects/mmd/runs/ops/spatial-rect-c4-fixed16-20261207/attempt-05/exit_code.txt; cat /home/luqie/projects/mmd/runs/ops/spatial-rect-c4-fixed16-20261207/attempt-05/results/receipt.json'`。启动前所有低成本准入、源/权重/cache身份检查已完成；若attempt05再失败，以具体原因结束本次CPU准入，不再无界重试。

## R47 RPSB 合成准入更正

天选 `runs/ops/r47-prep-04/rpsb/results/preflight.json` 实际回执为 `passed=true`、exit0、CPU、CUDA未初始化、2线程、合成128²、stage 10.0644秒、peak RSS 1065.78MiB。它 strict-load 了 R38-C3 Final100 EMA（SHA256 `cb8e887c7579c86ac440701591efd98abe182de867f286fae692eb06d43841be`）；桥接为907,239参数。零残差特征及 detector head 输出相同；head 对照在 `torch.no_grad()` 中。

旧版 [MMD_RPSB_preflight.md](MMD_RPSB_preflight.md) 曾误写首遍 backward 使用检测 loss。源码实际对融合特征平方均值调用 backward；projection 梯度范数6.97494、IR patch首遍梯度0。所谓第二遍是语义分支输出乘固定 `linspace` 探针的人工目标，IR patch梯度0.363382；没有创建 optimizer、没有执行 step、没有真实标签，也没有调用 `DEIMCriterion`。旧文档现已修正，明确这只是合成模块/autograd smoke。

另做了真实数据路径的只读审计，机器回执见 [rpsb_data_audit_20261207.json](evidence/rpsb_data_audit_20261207.json)。C3有效配置仍保存Windows绝对路径；其 `projects/mmd` 后缀对应天选实际存在的 `datasets/Train2000/visible`、`datasets/Train2000/infrared` 和 `runs/data/mmd-r11-coco/train.json`。训练annotation有1400张、12类、类别ID0–11；与固定H600 manifest文件名交集0；抽查的前两张有标注 RGB/IR 文件均存在。当前只核实路径、annotation身份和样本文件元数据，没有执行 detector/loss/CUDA。

为补齐训练证据，已准备 [`research/rpsb_detect_admission.py`](../research/rpsb_detect_admission.py)。它在GPU初始化前重定位并复核annotation/H600分割，使用实际1024 RGB/IR图像和真实标注；对R38母体strict-load后按 `backbone → RPSB → encoder → decoder(targets)` 接线，配置中的 `DEIMCriterion(outputs, targets, ...)` 参与两次真实反传。共享DINO trunk按设计冻结；其余母体模块沿用C3 requires_grad与AdamW param groups，IR patch复制参数使用原DINO参数组规则，其他bridge参数使用原全局组。首步允许零projection屏蔽IR patch梯度；第二次真实检测loss必须向patch提供有限非零梯度。入口记录参数实际requires_grad、分组、首/二步loss/梯度、参数变化、Adam状态、吞吐和峰值allocated/reserved，不保存checkpoint。

**RPSB真实训练准入：入口就绪，尚未运行。** R45仍占用RTX 5050；不得为了本轮探针挤占正式训练显存。GPU空闲后可使用 [MMD_RPSB_preflight.md](MMD_RPSB_preflight.md) 中的命令做两次工程更新；这不是正式长训或收益证据。

## 静态验证

本轮本地执行 `python3 -m py_compile research/spatial_rect/cpu_admission.py research/rpsb_detect_admission.py research/rpsb/preflight.py research/rpsb/model.py`、`bash -n research/spatial_rect/launch_tx.sh` 和 `git diff --check` 均通过。当前Mac容器没有PyTorch，未在本地启动模型或尝试替代天选环境。

## 最终验收更新

矩形CPU attempt05已完成，systemd ExecMainStatus=0、receipt passed=true。1张原始1024方形与适配后同CPU输出逐项完全一致；16张1344×768矩形均完成。总耗时86.780秒、矩形平均4.523秒/图、峰值RSS1887.74MiB。feature shapes为96×168、48×84、24×42，anchors21168。此为CPU工程准入通过，未评分AP、未运行GPU或完整H600，不能据此认定算法收益。机器回执：[rect-cpu-attempt05.json](evidence/spatial_rgbir_20261207/rect-cpu-attempt05.json)。

## C4 矩形 GPU 全 H600 配对推理(2026-12-07,R45 结束后)

天选 RTX 5050,FP32、TF32 关闭、batch 1;冻结 C4 Final100 EMA,H600 全 600 张。矩形 768×1344 使用 CPU 准入通过的进程内位置/锚点适配;正方形为同卡原始 1024² 对照。退出码 0,全程 213 秒,峰值显存 628 MiB 已分配,2 线程 CPU,无 CPU 绑核与内存限额(新资源策略)。同卡适配器对正方形输出逐位一致(16 张,最大差 0)。

| 候选 | mAP50-95 | AP75 | AP90 | AP95 |
|---|---|---|---|---|
| 历史冻结缓存 raw top100 | 52.924 | 55.92 | 24.76 | 9.28 |
| 同卡正方形 raw | 52.923 | 55.92 | 24.76 | 9.28 |
| 矩形 768×1344 raw | 49.314 | 51.90 | 19.61 | 4.47 |
| 矩形 NMS.70 | 49.373 | 51.78 | 19.46 | 4.44 |

矩形相对正方形:raw −3.609 pp(场景 bootstrap 95% CI [−4.94, −1.69]),NMS.70 −3.547 [−4.87, −1.63];AP90 −5.15,AP95 −4.82。同卡正方形相对历史缓存 −0.001 pp,说明 GPU 流程复现了冻结基准。

结论:对冻结 C4,零训练改用等像素矩形输入明显更差(CI 不跨零),不进入强池,不做融合评估。这只检验了“不重训、仅换输入形状与位置编码”;不能据此推断矩形训练后的结果,也未分解位置编码适配与长宽比分布偏移各自的贡献。机器记录:`evidence/spatial_rgbir_20261207/rect-c4-gpu-h600-{score,receipt}.json`;代码 `research/spatial_rect/{gpu_h600,score_c4_h600}.py`、`launch_gpu.sh`;天选 `runs/ops/spatial-rect-c4-gpu-20261207/full-01/`。
