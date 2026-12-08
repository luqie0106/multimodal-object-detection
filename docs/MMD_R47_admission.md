# MMD R47 冻结权重干预准入

## 目的与边界

R47延续R46冻结权重调查，只回答已有Final100/Best79对三个单尺度关闭及有效区bias修正有多敏感。依据：[R46最终尸检](MMD_R46_RGBIR_autopsy.md)、[R46静态审查](MMD_R46_static_audit.md)及其原始CPU证据。R46确认projection bias在采样全无效时仍可经gate注入；R47将该语义单独改为 `W·sum(w·v·f) + b·sum(w·v)` 进行冻结权重敏感性测试。

不改生产模型源码、冻结融合配置或检查点，不调用optimizer，不训练，不读Test1000。Linux systemd supervisor以串行阶段执行计算、评分及汇总；Mac仅用于开发和分析。R45的运行状态、训练进程及亲和性由调度器保护，不由R47工作负载修改。

## 阶段与停止规则

调度顺序固定为：Final100八图准入（actual、off8、off16、off32、biasfix）及逐臂评分；Best79八图actual/biasfix补充；RPSB及Depth/几何预研；在R45仍运行且实测预算允许时执行Final100 H600的同CPU actual、off8、off16、off32、biasfix，每一臂完成后先统一评分再启动下一臂。Best79不默认扩到完整H600。

R47 H600测量优先使用actual阶段保存的RGB主干特征；缓存按checkpoint骨干哈希、图像/IR/变换/源码哈希、设备、PyTorch版本、数值线程数和dtype绑定。缓存目录必须在系统盘且先通过可用空间估算。缺少空间时，该臂停止并留档，不能让写缓存影响R45训练盘。各臂的相同CPU实际前向作为配对基线；既有Round8 actual、IR-zero和前一张完整H600图IR候选只读复用。

CPU工作采用nice 19、ionice idle、taskset及数值库线程限制。只有8次R45更新持续接近基线且观测到空闲CPU和内存后才可扩核。可用内存低于3.5 GiB、R45更新连续变慢/状态变化、任务RSS越限或墙钟预算不足时，停止或暂停新增计算；R45进入导出、推理、评分或融合阶段时不再开始新H600臂。完整H600的报告同时列出固定池留存和CPU/GPU数值边界，CPU结果不直接替代GPU结论。

## 正确性准入

`research/r47/diagnose.py`固定核验EMA检查点SHA。每个checkpoint的首张固定样本把未插桩完整模型输出、复用主干特征的原生融合输出及插桩actual输出递归逐tensor比较；CPU门限为1e-6，GPU入口门限为5e-4。off8/off16/off32分别核验目标尺度输出等于原RGB特征、其余尺度输出等于原生融合结果。

biasfix在三尺度分别检查零有效权重时输出无残差、单位权重与原生projection等价，以及0.4有效权重只对线性样本应用一次；逐前向再核对其等于“原生投影残差减去无效区域projection bias”。这覆盖了有效区修正方程，并避免线性项重复乘mask。所有核验只读模型权重，不执行反向或参数更新。

CPU入口固定CUDA不可见，线程数由`R47_CPU_THREADS`控制并记录；同一H600 actual/干预序列保持相同线程族。可切换的CUDA入口默认FP32，关闭TF32与cuDNN benchmark并记录这些标志；当前部署任务不启用CUDA。

## 评分口径

每臂复用统一评分器，在固定V30 no-Full池中以该候选替换原Best槽：19个旧流 + 权重4的候选 + 权重4的C4，源NMS 0.70、WBF 0.75，固定原始32维RealCredit OOF头。报告包含原生和固定池mAP50-95、AP50、AP75、AP90、AP95；干预相对同checkpoint同CPU actual的逐指标差；相对current21和leave-Best-out20的GT-wise高IoU独有覆盖，以及经过候选NMS、WBF/RealCredit后的留存。

八图只作为准入诊断，不外推到600图。只有完整H600阶段可以描述H600指标。高IoU覆盖计数不是AP、逐框因果归因或测试集收益。每份评分记录来源、配置和产物哈希；`research/r47/summarize.py --run RUN_DIR`汇总已完成臂和计划内待评分臂，不把未排程的Best79完整消融列为失败或零收益。

## 执行结果

部署与实测进度以`runs/ops/r47-prep-01/`中的systemd回执、退出码、逐阶段结果、资源记录和`r47-summary.json`为准。本节应在CPU准入和实际调度完成后补入核验数字与未执行项；在这些回执到位前，不把入口实现状态表述为实验结果，也不据此推荐下一轮训练主线。
