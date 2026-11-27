# MMD R11：工程准备与决策

2026-11-27（JST）。本轮交付下一轮可证伪实验的最小训练、导出、评分和后台队列；没有启动GPU任务，没有访问或修改活跃RTfull作业。

## 已冻结事实与修正

| 项目 | 当前事实与证据边界 |
|---|---|
| 正式成绩 | 用户提供：01 F1 50.1%；02 F2-replace50.8%；03 R9-B enhanced52.3%；04 F3 51.6%；05 F3+RT1400 **52.9%**，2026-11-27 09:16提交成功（时间沿用平台记录） |
| RTfull | 用户确认真实CUDA Smoke退出0；当前正式训练优先级不变，本轮未独立查询远端进度 |
| YOLO26 | R10统一单模46.0635%；增强体系没有稳定加入/替换收益，暂缓full，保留缓存 |
| 评估 | 冻结1400/H600用于探索；H600历史反复选择，不能作新独立确认集；Train2000模型H600不作泛化证据 |
| 定位瓶颈 | enhanced H600 AP90约20.60%、AP95约5.98%，支持研究高IoU误差，不能据此证明标注错或预测70%可达 |

已读取并综合两份R10报告。接受新定位架构、RT多视图、IR独立信息的实验优先级；不采用历史留出增益乘固定系数预测线上、将历史增益相加，或凭共享几何偏差认定标签噪声。目标保持55%→60%→65%→70%，目标不是提分预测。

## R11-A：DEIM-D-FINE

代码：`r11_deim.py`、`r11_deim_runtime.py`、`r11_deim_setup.py`；配置 `mmd_r11_deim.json`。官方来源 `https://github.com/Intellindust-AI-Lab/DEIM`，固定commit `09d35d53d39ee3145a1e61e3a989b28b9468d1dd`。已审查的官方源码快照位于 `runs/val/mmd-r11-source-audit/deim/`，不是本项目重写的模型框架。

假设：FDR分布式回归细化、GO-LSD及DEIM Dense O2O/MAL可产生现有RT1400没有的高IoU匹配。首轮RGB1400/H600，1024，AMP，100轮。优先L，有限失败后M，再S；不进行完整规模穷举。公开COCO初始化URL在配置中，远端下载时记录SHA256和官方版本，显式重置12类分类头，保留骨干与回归权重；空间anchors按1024重建。禁止接受未知非分类层形状差异。

官方模型/损失/匹配、增强和epoch训练复用上游。仅适配MMD数据、累积更新、停止和checkpoint生命周期。动态源码补丁绑定已审查epoch函数文本，位置不一致立即失败。COCO转换保留类别0–11、图像身份和原始尺寸；原始GT不改。官方COCO训练loader会将越界框裁到图像范围，这是训练预处理，不是改写标签文件。

| 配方项 | R11设置与理由 |
|---|---|
| 优化器 | 官方各规模AdamW/betas/衰减/分组；基础LR按有效batch2/参考32线性缩放，具体值保存effective_config.yml，不能与RT AdamW配方混同 |
| 调度 | 官方flat-cosine，100轮、flat50、noaug12、3轮warmup；逐iteration跟踪/保存调度位置 |
| 增强 | 保留官方Mosaic、颜色/扩展/IoU裁剪/水平翻转、Dense O2O、mixup；策略边界[4,50,88]，mixup[4,50]，关闭空间随机多尺度以限定8GB风险 |
| batch | L/M首选物理2；OOM或512MiB余量门禁失败才物理1累积2；S物理2。有效batch2不代表BN/mixup等价，batch1的mixup可能与自身混合，作为配方局限记录 |
| 选择 | 最后第100个有效epoch，EMA导出；不按H600选择回滚epoch，不照搬官方阶段切换时的验证优选回滚 |
| 恢复 | 原子保存FP32模型、EMA、optimizer、scheduler、GradScaler及RNG；加载核对epoch、LR、AMP和EMA更新数；derived invalid anchors的合法+inf与valid_mask核验，其他非有限张量拒绝 |

当前选择最后epoch的实现改变了官方验证驱动阶段回滚，保留训练损失与增强核心机制；它是本项目明确的实验配方，而不是声称完整复现官方COCO成绩。CPU测试执行了已固定的官方epoch函数，检验累积2时4个微批只有2次optimizer/scaler/EMA更新。

真实Smoke沿用100轮日程，epoch1计划中断→恢复epoch2→FP32检查→24图导出。依赖解析、官方模型完整构建、权重实际映射、AMP数值和8GB吞吐尚待Windows CUDA，不能以本地测试替代。L/M失败仅在OOM/显存余量时降级；软件错误立即停。若所有1024配置失败，仅说明当前实现/预算不准入，不淘汰整个架构；640短Smoke可另行制定，不以其结果代替1024正式证据。

候选不机械复制RT NMS：保留两套无NMS缓存，主协议每query最大类（最多300），另保留官方flattened query×class top300，多标签可重复query。均conf≥.001、FP32、square scale-fill、标准化xywh；统一评分最终top100。原始head协议分开评分，不隐式当成同一检测器。正式训练后自动导出H600、单模、F1加入/R0槽替换及enhanced固定预算融合、YOLO11/26/RT对照和独有匹配。

## R11-B：RT多视图

代码 `r11_rt_views.py`、配置 `mmd_r11_rt_views.json`。只使用RT1400现有checkpoint；原始1024缓存按sidecar与SHA核验后复用，不重生成。新增1024水平翻转及1280两个视图，翻转按原图宽度映射回坐标，每次重置Ultralytics predictor避免翻转预处理泄漏。

六个预定义对照：原1024、翻转单视图、高分单视图各权重4；原+翻转2/2；原+高分2/2；三视图各4/3。每视图独立class-aware NMS.70、F1十二路不变、WBF.75、最终100框，RT总权重始终4。冻结enhanced52.983937%必须在1e-7容差内复现才接受评分。

自动保存AP75/90/95、视图匹配phi相关性及高IoU独有命中。小目标按预先固定标准化GT面积<.001，中目标<.01；这是相对尺度诊断，非COCO像素面积AP。没有裁片或YOLO视图新组合搜索；现有两个新视图提供足够下一步信息。若增益≥.3pp且AP90无明显退化，再做一次定向场景配对统计，必要时检验一个明确YOLO视图替换，不先建穷举网格。

RTfull当前训练与固定提交配方不变；RT1400多视图正结果只支持准备新导出，不自动移植或改写活跃任务。

## R11-C：IR独立检测器

代码 `r11_ir.py`、配置 `mmd_r11_ir.json`；详见 `MMD_R11_IR_spec.md`。Train2000全部2000 IR文件审计为8位RGB格式，1851 PNG/149 JPEG；只有121张三个通道完全相同。因此不能擅自当成单通道热图做逐图归一化。原文件字节复制到派生visible目录，普通BGR图像loader读取，不改像素、不再次降位深。

固定1400/H600、YOLO11s COCO初始化（SHA `85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5`）、seed0、1024/b4、NBS16、60轮，与历史B的请求配方一致。auto优化器按成熟实现解析为AdamW/lr.000625/momentum.9，运行时核对；最佳H600 fitness选择best.pt，选择偏差明确保留。last.pt保存FP32恢复状态，Smoke预览使用恢复后的last，正式导出best。

重点看独有高IoU匹配与F1/enhanced有限融合，不仅看单模AP。共享评分器输出AP75/90/95、类别/场景新颖性/相对目标尺度命中及与RGB/RT的匹配相关性。32图CPU诊断的低亮度组仅为描述性桶，不能直接充当全H600困难场景；遮挡尚无冻结人工标记，不把主观选图变成证据。若后续IR有信号，再在冻结难例定义下核查机制。负结果暂停检测器级IR路线，不否定特征融合/蒸馏。

## R11-D：CPU诊断已完成

详见 `MMD_R11_data_diagnostics.md`；原始数据在 `runs/val/mmd-r11-data/`，退出0，有命令/配置/哈希索引。固定seed11027取32组Train2000样本，无Test1000。

样本中三模态尺寸全部一致；30份Depth为uint16，现有高字节编码确有量化损失，例000943从15691种值变71种。这是信息表示变化，未证明被丢位数包含有效目标信息，也未证明导致掉分。边缘平移探针78%最优值触边，相关性中位数仅.146，不足以测定真实配准误差。**不改输入、不改标签、不实施配准修正**。

R5-A RGB+IR正负场景变化仍受小场景与选择影响；现有共享定位偏移也不能证明标注错。下一机制实验仅在IR独有检测/定位、或固定Depth编码对照有证据后开展。本轮不堆跨模态注意力或新增复杂监督头。

## R11-E：RF-DETR条件准备

规格 `MMD_R11_RF_admission.md`、`mmd_r11_rf_admission.json`。官方rfdetr1.12.1/Small，独立环境、640/b1/累积16、预注册24轮；DINOv2表征互补为假设，无MMD收益或8GB适配保证。数据类别方案、原始候选/归一化坐标、完整Lightning checkpoint恢复及FP32检查已列规格。

**仅规格，未实现RF训练停止回调、未安装/下载/训练，未加入自动队列。** 必须先验证官方支持的epoch停止与恢复hook再启动；文档代码示意不能直接作为正式队列。预训练链与比赛允许范围在晋级时核对，不能把所有视觉预训练自动视为COCO初始化。D-FINE不必失败才能安排RF，其价值是不同表征假设。

## 队列、停止条件和晋级

| 顺序 | 实验/对照 | 资源估计及准入 | 后续决策 |
|---|---|---|---|
| 当前 | RTfull既有正式任务 | 不触碰，不按估计时限终止 | 沿用冻结部署 |
| 1 | RT1400两个新视图/原单视图 | 2×600推理；速度/峰值待测，不承诺分钟数 | 固定总权重+.3pp且无明显高IoU退化才补统计 |
| 2 | IR恢复Smoke/正式60轮 | 真实每epoch耗时×60估算总时间；不直接沿用RGB历史时长 | 高IoU独有信息或≥.3pp有限融合收益再研究；否则暂停 |
| 3 | DEIM有限Smoke/唯一100轮 | L→M→S有条件降级；epoch实测×100估算，不虚构8GB适配 | 与RT单模、F1/enhanced对照，以互补净收益决定full，不唯单模 |
| 4 | RF条件实验 | 规格阶段；实现并验收停止/恢复hook后另选时段 | 不因D-FINE单次正负机械决定 |

所有GPU阶段等待R10正式Train最终退出0并获取共享互斥。后台计划任务+Job Object、分离stdout/stderr、exit_code、遥测、协作停止、每正式阶段至多一次已分类资源故障恢复，无时间硬上限。用户手动启动；本轮不自动提交平台。

评分≥+.3pp且AP90退化小于.5pp只是定向统计资格，不是部署准入。只对实际有价值的候选补场景Bootstrap；配对统计、低光/新场景一致性、独有检测应共同判断。没有新信息或差异微小时停止搜索。正式full晋级需人工审查缓存与有限对照；不根据Test1000榜单选择规模、参数或权重。

## 验证与文件清单

本地 `fusion/bin/python -m unittest tests.test_r11_candidate_eval tests.test_r11_deim tests.test_r11_ir tests.test_r11_multimodal_diagnostics tests.test_r11_rt_views`：32项通过。系统python和fusion均无pytest，直接用仓库unittest，无安装依赖。最终验证记录见 `runs/val/mmd-r11-local-validation/`。PowerShell解析脚本已交付，本机无pwsh，Windows/CUDA仍待实机。

新增：7个 `r11_*.py`；4个 `mmd_r11_*.json`；`run_mmd_r11_windows.ps1`；`r11_push.zsh`；5个Python测试及1个PowerShell测试；5份 `docs/MMD_R11_*.md`。修改：`.gitignore`（独立环境/外部checkout）及 `docs/MMD_global_research_backlog.md`。此前R10/R9未跟踪文件不视为本轮新增，不擅自提交或清理。

源码推送与远端验收、用户手动队列、状态/停止/恢复和结果拉回，见 `MMD_R11_execution_plan.md`。原始证据索引：数据 `runs/val/mmd-r11-data/run_manifest.json`；源码审查 `runs/val/mmd-r11-source-audit/deim/`；本地测试 `runs/val/mmd-r11-local-validation/`；待执行远端 `runs/val/mmd-r11-jobs/job-<JobId>/{plan,stages,status}.json`、阶段日志和退出码、Smoke准入及候选report/comparison。达到本地准备交付标准；后续不确定性由真实CUDA门禁解决，不继续扩大文献研究。
