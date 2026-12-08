# RPSB 下一轮研究方案

日期：2026-12-08。本方案基于Final60参数审计、两张Train1400 CPU前向、固定gate=.01反事实、R19几何案例和正式训练资源回执。它定义下一步可证伪实验，不启动新训练。

## 结论与首推

下一步先检验RPSB的门控退化和采样器塌缩，不先扩大IR trunk或加入LoRA。正式Final60 EMA仍能从真实IR产生明显语义特征：两张Train1400图上，DINOv3 IR语义tap的real-vs-zero相对L2约0.59–1.50，投影特征与RGB特征同量级或更大。失效发生在更后面：所有采样尺度的gate空间值都低于0.01、均值约1.4e-6至3.2e-5；经gate后的residual/RGB约4.48e-6至6.47e-5。四点softmax几乎完全落在单个点，预测offset在两例中都集中于每轴±80输入像素边界。

Gate反事实只对第一张RGB图00000008.jpg固定gate为0.01，其他EMA参数不变；第二张shuming_1256_00000326.png只提供shuffle IR输入，没有作为第二个RGB反事实样本。第一张RGB图的learned-gate real residual/RGB三尺度为[3.85e-5,6.47e-5,4.48e-6]，固定gate=.01后real模式为[2.245%,1.666%,1.144%]；跨real/zero/shuffle模式范围约1.1–2.7%。固定gate下real-vs-zero/shuffle融合特征相对L2约0.26–0.79%。Top300预测按类别用Hungarian最大IoU配对、未设IoU门槛：第一张RGB图原gate时配对300/300、平均IoU约0.99999，fixed-gate后与zero/shuffle配对297–298/300、平均IoU约0.9926–0.9928；配对数不是recall。该反事实证明训练后的gate会把侧路残差显著压小，也显示抬高残差会移动部分框；它没有AP结论，不能把0.01当作生产gate值。

因此首推RPSB-v2的最小路线是：保持RGB-only Final60为共享母体；保留当前对IR内容有响应的语义支路；先固定小融合系数作机制检查，再单独训练受控offset；通过后才做短程配对检测。暂时不加LoRA、不解冻共享DINOv3 trunk、不增加offset范围或cost volume。projection bias只占weight项范数约0.3–1.1%，当前样本不支持把bias泄漏列为主因；边缘mask会抑制部分残差，但未证实模型靠mask捷径。

## 证据边界

RPSB和RGB-only Final60使用同一C3 Final100 EMA、Train1400、1024、batch2、BF16及42000次更新。H600 NMS70结果分别为RPSB 55.9385、RGB-only 55.9721、C3 54.1487 mAP；RPSB相对RGB-only为−0.0337pp，95% scene bootstrap CI [−0.833,+0.447]pp。完整真实/零/shuffle H600消融没有显示IR内容的稳定平均AP收益，但Final60 CPU前向在其中一张小有效区样本上出现了预测响应差异，不能把结论写成“模型完全不看IR”。

参数审计确认IR patch embed初值逐张量复制自C3母体，Final60相对更新L2约1.72%；三尺度semantic_projection的约65–67%相对更新由seed4702和确定构建顺序重建初值，因为正式run没有保存bridge初始快照。offset/weight/gate/projection终态参数均非零。patch学习率为5e-6，其它bridge组为2.5e-4，前2100步另乘二次warmup。日志只有梯度非零计数（patch 41999/42000、projection 42000/42000），没有梯度幅值趋势。参数移动不等于有效IR收益。

普通真实/零/shuffle前向覆盖两张Train1400 RGB图；固定gate反事实仅有第一张RGB，第二张仅提供shuffle IR来源。它不说明退化在何时形成，也不能代表全训练集。真实样本中的IR↔RGB位移分布仍未知。详细参数见[静态回执](evidence/rpsb_final60_diagnosis/static.json)、[特征前向](evidence/rpsb_final60_diagnosis/forward.json)、[固定gate反事实](evidence/rpsb_final60_diagnosis/gate-intervention.json)。

## 空间边界对设计的约束

R19样本00000376.jpg的RGB GT中心约481px，IR响应中心约409–410px，原图横向差约−71至−72px。双方正式导出记录以及TX上的PIL尺寸检查均确认源图640×360；1024×1024直接Resize令x倍率为1.6，因此IR位置映射到1024输入后约比RGB中心左113.6–115.2px，采样器需要负向offset约−115.12px。GT宽36px缩放为57.6输入像素。当前每轴80px上限覆盖不到这条单例响应，短缺约34–35px。该判断只针对这个历史H600样本，不给出Train1400发生率，也不证明RPSB失败的因果来源。换算与两臂尺寸来源SHA见[单例坐标receipt](evidence/rpsb_final60_sampler/r19_resize_boundary.json)。

保留当前±80作为第一轮采样器诊断边界，不按这个H600样本调大范围。offset特征测试要显式包含一个约−115px的越界负控，并记录当前算子会在80px处截断。如果未来Train1400独立审计发现许多真实位移超过80，再评估“粗全局位移 + 小局部残差”，优先于无证据地扩大局部采样。

## 三级验证门槛

### 1. 固定小gate机制干预

已完成：固定gate=.01反事实只作用于第一张Train1400 RGB图00000008.jpg；第二张shuming_1256_00000326.png仅提供shuffle IR来源，不是第二张RGB干预图。offset、权重、特征和decoder在输入模式下正常计算，未训练、未评分AP。第一张RGB的real残差/RGB由[3.85e-5,6.47e-5,4.48e-6]升至[2.245%,1.666%,1.144%]；real/zero/shuffle所有模式合计约1.1–2.7%。同类Top300预测用不设IoU门槛的Hungarian最大IoU配对，fixed-gate后配对297–298/300、平均IoU约0.9926–0.9928；配对数不是recall。结论是自由gate确实会压低残差，固定小gate会改变候选；生产价值未验证。

首轮建议把0.01当作反事实探针值，不把它写成最终模型常数。若固定gate没有区分真实IR和zero/shuffle，或者误差显著扩大，停止RPSB-v2检测阶段，保留RGB-only Final60。

### 2. Offset单独学习

仅在gate干预显示真实IR能产生有限、可控特征差异后，做缓存特征上的offset小实验。输入特征来源固定为RGB-only Final60 EMA的RGB金字塔，以及RPSB Final60 EMA的IR patch embed与semantic_projection；两者checkpoint SHA及模块来源写入回执，所有语义特征提取权重冻结。丢弃Final60已饱和的offset预测权重，按模型源码重置offset.weight=0、offset.bias为原来的四轴向±0.2 logits（约±15.79输入像素）。固定四点采样权重均匀、固定gate=.01作探针；只更新offset预测头。人工将IR特征内容向x/y平移 +s，未扰动IR特征作为同图基线，监督采样offset增量Δoffset≈+s，不把原始未知配准offset设成零。

训练与验证先在有效mask恒为1的共同内区进行，mask保持不变来隔离内容位移；设置mask-only负控，内容不动而只改mask时offset不应跟随。再独立检查边界内容和mask同步移动。人工扰动可验证学习器响应和符号，不能当成RGB↔IR真实配准标签。验证图与扰动组合与训练不同；当前±80范围内要求增量EPE中位数≤2个输入像素，非零扰动轴的方向错误率<1%，且EPE≤4输入像素的成功恢复率≥95%。约−115px历史例明确标作超范围负控。若需要人工对应关系来判断真实配准，另行生成Train1400随机/分层样本联系表并等待人工标注，不用H600或Test1000选择。

### 3. 强RGB母体公平短程检测对照

只有固定gate探针和offset增量实验都通过，才比较RPSB-v2与RGB-only续训控制。两臂RGB检测器都从同一RGB-only Final60 EMA完整初始化，Train1400样本顺序、增强、seed、分辨率、batch、precision、母体optimizer分组、梯度裁剪、EMA和更新数完全一致。RPSB臂额外复用上节明确绑定的RPSB Final60 IR patch/projection，并导入已通过delta-offset检查的新初始化offset；gate=.01仍仅作诊断探针，四点权重保持均匀；RGB臂不接IR模块。记录首批RGB与targets digest。复用已训练IR分支会带有额外的历史Train1400训练计算；两臂只匹配本阶段RGB母体和更新预算，不称总预训练算力公平，side-branch lineage需随回执保留。

短程最多1000次更新；若当前门槛任一不通过，不跑检测对照。明确短程日程：offset-head学习率1e-4，前100步线性warmup至目标值、之后900步固定；RGB母体各optimizer组以C3当前配置学习率的0.1倍为目标值（普通组2.5e-5、低LR组5e-7），同样前100步线性warmup后固定；两臂完全相同，不套用2100步二次warmup。此schedule为建议未执行。达到短程阶段后H600采用预注册NMS70 mAP50–95为主指标，RPSB-v2相对等预算RGB-only控制的配对scene bootstrap 95% CI下界须大于0；同时在同一固定Final EMA下，真实IR还须分别优于zero_keepmask和shuffle_keepmask，两个配对scene bootstrap 95% CI下界也都须大于0，才通过IR内容利用门槛。只胜RGB续训而real-vs-zero/shuffle差异近零，不得升级长训。若短程样本量令CI过宽或下界未过零，按未通过处理，不启动长训。并报告AP50/75/90/95、逐类AP、高IoU候选和预测配对统计。H600已有较多历史使用，CI不能消除选择偏差。当前任务不启动新增长训、不跑Test1000。

## 架构选项与优先级

首推按顺序执行固定gate反事实 → 固定均匀权重的offset增量学习 → 短程公平检测。它沿用对IR内容有响应的语义支路和RGB Final60母体，只控制已观察到的gate/权重/offset退化。一步只改变当前阶段所测变量；未通过就停。

次选只在offset实验支持后考虑“粗全局位移 + 小局部残差”，用于训练集真实位移普遍超过±80的情况。现在没有Train1400位移统计，先不实现。IR专用adapter/LoRA只在gate与位置对应已通过而语义层响应仍弱时考虑；若确需适配，挂在IR分支上，不改RGB共享DINOv3参数。完整双主干、独立IR detector、cost volume或直接复制RGB框监督目前不推荐。

若Train1400审计显示大多数样本没有可靠IR对应、IR响应稀少或方向依赖场景/运动，停止空间对齐路线并保留RGB-only生产候选。R19单例足以说明局部±80对该图不够，不足以支撑全局warp。

## 资源预算

以下按已完成正式run作基线；新方案均为计划估计，执行前须短准入。

| 设备 | 已有实测 | 下一步预算 |
|---|---|---|
| RTX5050 8GB | 60个正式epoch：RPSB allocated/reserved峰值5445/5530MiB，nvidia-smi峰值5692MiB；RGB-only为3196/3304/3466MiB。RPSB总时长22338秒，epoch中位更新0.517秒；RGB-only总时长13526秒，约0.303秒/更新。此前stress准入max 6218MiB，作为保守基线。 | gate固定本身几乎不增加参数/激活；缓存feature的offset单独阶段可CPU执行。若双视offset loss在GPU上计算，计划增量约0.1–0.3GiB，建议短准入按6.2–6.5GiB峰值上限准备；这是由6218MiB stress基线加双视特征/头开销估算，不是实测。1000步若沿旧RPSB/RGB吞吐分别约8.6/5.1分钟纯更新，两臂约14分钟，含加载、保存和统计预留30–60分钟。 |
| RTX2080Ti 11GB | 没有本任务同配置的速度、峰值或BF16实测。 | 预计显存上限需求按与5050同范围6.2–6.5GiB规划，但卡上精度与速度须实测。先查PyTorch BF16支持并跑短准入；若不支持，FP16控制与多模态臂必须同卡同精度配对，不跨卡或精度比较。 |
| CPU | sampler生产算子数值测试在天选CPU约0.02秒；Final60特征诊断两图见独立回执。 | 固定gate反事实已在CPU完成。缓存offset学习可先CPU试验；完整检测器CPU前向不扩成H600多模式重算。 |

新结构工程复杂度为中等：gate设置已有诊断插桩；offset阶段需缓存IR/RGB特征、生成双视训练对、实现delta loss与mask负控、保存逐点回执；短程检测复用现有训练器与导出路径。加入coarse全局位移或IR adapter会增加独立模块和训练控制，先不计入首轮预算。

## 停止与升级条件

如果gate固定后real与zero/shuffle仍无法分开，停止加大模型并保留RGB-only Final60。若delta-offset在未见扰动上失败，查符号、归一化、饱和和mask泄漏；修复一次仍不通过就停止offset方案。若人工训练集审阅确认常见位移超过80，才立项评估coarse全局对齐；若真实对应无法确认，不宣称配准完成。只有机制指标通过且短程RPSB-v2相对等预算RGB-only控制呈现正向scene bootstrap下界，才提交下一阶段长训方案；当前没有启动新增长训。
