# MMD R26 实施报告

日期：2026-12-01。**核心实现、冻结配置和本地最小CPU准入已完成，交由Claude进行Windows真实CUDA准入及正式执行。** 本报告不是R26效果报告。正式最佳V10 **57.5%**，H600 **58.4621190008%**；目标58.5%→60%→65%→70%，截止2026-12-27。

## 1. 决策与交付范围

[R25最终交叉审查](MMD_R25_cross_review.md)正式封存R24-A/B及其失败归因阶段。接受A错误替换、B幅度/方向信息弱、合成迁移失配的主要结论；“GI增益主要来自少替换”保留为推断；Claude优化探针不是单因素尺度修复；原生分布共同推荐不算完全独立双证据。

R26两条独立路线均从V10出发，不相互串联。只复用现有权重、环境、数据及候选；没有完整亲本重新训练、Test1000研究或V12候选。正式CUDA未启动，未安装依赖、下载数据/权重或提交Git。

冻结配置`mmd_r26.json` SHA256：`fa9672ee6d0d4cb59a8c5319217a719f5a46d22dcd4c5d28e6f37f9cf3db3007`。精确增量同步清单已生成：`runs/ops/mmd-r26-delivery/push.json`，共52项源码/配置/文档文件，按实际SHA增量传输。

| 本次文件 | 职责 |
|---|---|
| `mmd_r26.json` | 全部冻结参数、输入、门槛、3.5小时总GPU预算 |
| `r26_data.py` | 复用内部场景划分、Train1400监督、完整V10成员/原始DEIM身份映射 |
| `r26_native.py` | DEIMv2 eval只读hook、物理分布统计、逐图可恢复导出 |
| `r26_a.py` | 增量定位诊断、Geometry/Distribution/shuffle固定逐边融合 |
| `r26_boundary.py` | 可训练高分辨率边界头、在线扰动、训练/验证/迁移、内部闸门 |
| `r26_pipeline.py` | 子进程隔离、预算、逐项产物、评分、统计、自动条件接续、交付清单 |
| `run_mmd_r26_windows.ps1` | Windows计划任务、共享GPU mutex、分离日志、退出码 |
| `tests/test_r26_contracts.py` | 数值/模型/恢复合同CPU验收 |
| `docs/MMD_R25_cross_review.md` | R25最终结案与证据边界 |
| 本文、`docs/MMD_R26_execution_handoff.md` | 实施与精确执行命令 |
| `docs/MMD_current_status.md` | 当前正式状态与R26准备状态 |

`runs/`、权重和缓存已有Git忽略规则，无新本地产物类型需要扩展`.gitignore`。历史工作区改动归属保持；本轮无生产配方/生产源码改动。

## 2. R26-A：原生分布与最小融合

### 实际pin与分布语义

实际源码pin **`f005f50ce565e63f6c298feccb51901a98c3d035`**，沿用 `mmd_r15_deimv2.json` 与V10 Best87 EMA。关键实现：

- `engine/deim/deim_decoder.py:198–218`：累积四边logits、`Integral`、`distance2bbox`及内部返回；外层eval仅裁去分布输出，内部仍真实计算。
- Large配置4层、eval_idx=3，当前默认reg_max=32；**实现按运行时reg_max/实际support读取**，不硬编码导出为4×33。CPU合同另外覆盖reg_max=16。
- `dfine_utils.weighting_function`是非均匀支持。实际`up=.5/reg_scale=4`时support端点±4、中心0，中心附近更密；运行时保存真实张量值。
- 参考为第一解码层`pre_bboxes.detach()`的 **cx,cy,w,h**，不是最终框或最后迭代reference。设支持`z`、`s=abs(reg_scale)`：

  `left=cx−(.5s+z)×w/s`；`right=cx+(.5s+z)×w/s`，上/下同理使用cy,h。

  物理std为support分布std乘`w/s`或`h/s`，再乘原图宽/高可得像素；统计使用裁剪图内之前的分布，最终候选仍按原契约裁剪。宽度不是已校准误差方差。
- 当前LQE取四边top4概率及其均值，MLP输出共享定位质量logit并加到各类别logit；导出pre-LQE logits及真实加值，诊断既控制最终分类分数也控制LQE加值。

### 导出契约

复用原R15官方val loader、RGB square1024、ImageNet normalize、FP32、EMA strict加载、eval/inference_mode。只在内部decoder、integral和最终LQE注册只读forward hooks；不调用`train()`或`deploy()`。

每图保存：全部query四边logits、reference、support/up/reg_scale/eval_idx、原query序号、原最终分类/框、pre-LQE/加值、query-class flatten top300索引、有效候选到top300映射、分布统计。单独association shard保存NMS后的原始row ID、完整WBF成员及原top100簇ID。这里query ID指decoder输出的0…Q−1索引，不是编码器flatten token ID。

CUDA Smoke对固定3张H600图执行hook开/关双前向，要求分类/框张量精确相等。正式600图逐图要求转换后的原候选列表**逐值、逐顺序等于原R15候选**，不接受近似坐标匹配。均值物理解码另以`atol2e-6/rtol1e-5`检查浮点公式。各图分片原子保存，已完成分片恢复不重推。

### 固定诊断与非标签融合

诊断绑定原V10 anchor最大同类IoU≥.5的GT，然后度量簇中DEIM成员四边真实绝对误差。统计包括std、variance、80%宽度、熵、平方概率集中度、逐类别/尺寸/边/簇支持数。

主诊断：`log(std_px+.5)`与`log(abs_error_px+.5)`，用5折场景外预测残差化，固定Ridge α=1；控制目标宽高、分类logit、成员相对其他家族几何偏差、支持数、类别、边ID，再加LQE增量对照。报告不控制/控制LQE结果及5折一致性。该残差化使用H600标签，**只是研究性诊断，不拟合融合权重，不是生产OOF证据**。

- 偏相关≥.20：达到信息参考门槛。
- 偏相关<.10或5折正向不足4折：停止A，保留诊断；B独立继续。
- [.10,.20)：只有弱信号，允许本次已冻结的廉价融合矩阵；不解锁复杂架构/搜索。

完整复用原V10候选关联/成员；固定四项：Identity、Geometry、Distribution、Distribution-shuffle。归一化每条边原始量：

| 模式 | 输入量 `u` |
|---|---|
| Geometry | DEIM边与该簇其他家族原加权均值的绝对差 / anchor宽高 |
| Distribution | 真实解码std / anchor宽高 |
| Distribution-shuffle | 上述真实四边向量在同类别×尺寸桶做完整置换，跨场景；保持每桶统计多重集 |

所有非Identity使用同一无标签映射：`m=clip((桶内逐边median(u)+1e-6)/(u+1e-6), .5, 2)`。归一化由该固定H600候选集合自身计算，属于无监督transductive统计，不宣称已有可部署跨集合标定。

只乘DEIM成员原坐标权重。以原WBF anchor做差分更新：

`new=anchor + Σ_DEIM[w×(m−1)×(member−anchor)] / [Σ_all w+Σ_DEIM w×(m−1)]`

`w`为原家族权重×原分类分数。该形式保留原float32 WBF舍入，m=1逐值返回identity；其他检测器权重、所有最终分数/类别/顺序/top100不变。无效框回原框。函数/上下限仅这一版，不按H600调参。

## 3. R26-B：可训练边界分布精修器

### 架构

- 原分辨率RGB局部crop，context=1.5，224×224；官方ResNet18 `f37072fd…e07ec` strict初始化。
- conv1+BN+ReLU+layer1，移除maxpool以维持**stride2/64通道**；早期卷积、残差block及BN affine可训练，BN running stats固定eval。没有冻结特征缓存。
- 完整64通道经可学习1×1投影至32；全目标64通道2×2语义context经线性映射32维。
- 四边统一 **切向8 × 法向33**；法向统一向外，左/上符号负、右/下正。围绕anchor边±.20宽/高采样，含位置坐标及边ID。
- 共享小卷积提取边带，沿切向平均保留法向；与几何32维、全目标context、边ID和法向位置拼接，输出33桶位置logits+每桶fine offset。
- `argmax桶中心 + .5*tanh(offset)×桶距`单步连续残差。Identity head预测整框是否保留；阈值固定.5，不强制替换候选，不使用置信度重排。
- Geometry使用同一位置/边ID/几何及输出目标，不输入图像；Image-aware为主；Image-shuffle同架构、同采样监督打乱图像。没有Transformer、关联、级联或AB融合。

### 一致监督

唯一残差单位是**向外法向/anchor宽高**，训练与推理都使用同一`apply_residual`，无k系数。

损失等权相加：桶CE、选中GT桶fine SmoothL1 β=.1、最终部署proposal的归一化残差SmoothL1 β=.1、正例proposal GIoU、Identity BCE。桶和fine监督使用clip±.20目标；连续框/GIoU用实际裁剪后proposal。Identity标签是当前detached proposal较anchor绑定GT IoU改善>.001且为正例；负例监督keep。推理不接收GT。

正式指标评价**门控后真实部署残差**，同时另报未门控proposal诊断，不拿后者替代准入。残差R²采用逐边去均值后汇总SSE/SST，评价需求不截断；边方向`|需求|>1e-4`；改善/退化容差`1e-6`。另报逐边R²/MAE比、预测/需求均值中位数/RMS、超范围比例及负例漂移。

### 在线数据与冻结训练

复用R24场景划分：Train1400内部 **1096图训练/304图验证**，场景交集0；合法GT对象 **8175/2214**。不使用旧固定抖动缓存、不拟合任何H600残差分布。

每epoch固定8192个在线样本：从训练对象重采样，中心位移+log宽高扰动为相关结构，另加小独立边噪声。预设尺度混合`.01/.04/.10`、中心clip .16、log尺寸clip .20、fine-edge尺度为主尺度的1/4且clip .04；这些是设计常数，不是从H600统计回归得出。参考R25的是“中心/尺度相关、非独立成员”的结构教训。25%概率构造背景或错类identity监督，对全同类训练GT核对IoU<.1。

验证固定2次/对象，共4428样本，不随epoch变化；**只用固定final6，不内部选最佳轮、不全1400重拟合**。每模式AdamW：主头lr1e-3，早层lr1e-4，wd.01，batch32，workers2，seed26；AMP+GradScaler，梯度范数上限5，GPU reserved≤6GiB。六轮共1536更新/模式；三个学习对照均完整执行。

### 打乱契约及稀疏桶处理

每分区独立，同原目标类别、跨场景、优先同尺寸桶；稀疏桶取同类跨场景log宽高最近donor。该规则在任何R26效果实验之前由真实CPU数据就绪检查确定：训练8175对象中**1**个跨尺寸桶，验证2214中**15**个，H60060000框为**0**。

真实/打乱均先按**recipient原像素crop宽高**重采样，再变成224，保留recipient类别/几何/尺度契约；donor图像用自己的独立扰动，绝不套用recipient抖动，否则会泄漏边界残差。仍不存在同类跨场景donor则失败，不使用同场景回退。跨尺寸处理不是精确保留原图纹理频谱，记录该限制；A的分布打乱则是严格桶内无重复置换。

## 4. 自动闸门和执行次序

完整次序：

`CPU prepare/Identity评分 → CUDA Smoke(A3图+ B三模式) → A600图导出 → CPU诊断 → 条件A三融合逐项评分/统计 → B Identity内部验证 → G训练/内部验证 → Image-aware训练/内部验证 → shuffle训练/内部验证 → B内部闸门 → 条件H600逐项推理/评分/统计 → complete.json`

A科学失败不阻断B；工程失败立即退出，原失败保留，恢复当前未完成阶段。每个训练`train.json`、内部验证`internal.json`、H600评分`result.json`完成后即独立可读并更新`progress.json`。

**B内部准入（全部满足）：** 部署R²≥.30；比shuffle至少+.15；比Geometry>0；原anchor IoU≥.85的平均净IoU改善>0；四边MAE均不高于Identity。失败不访问H600做B推理，不加epoch/容量/参数搜索。

**A及条件B的H600准入：** 主候选ΔmAP≥+.30pp、300次场景配对CI下界>0、优于两个对照；AP90/AP95任一CI上界<0或二者点差同时<0判系统性退化；至少3类正向、5个固定场景块至少4块正向、分别删除最大8场景后主差仍>0。详细class/size/fold/CI全部落盘，不只保存pass。

门槛通过只支持进一步独立验证，**不自动生产/提交**。bootstrap仍是固定预测条件区间；H600历史选择、Best87选轮和Train1400/H600共享232场景风险保留。R26-B内部是合成场景验证，不是训练内亲本候选、更不是真正亲本OOF。

## 5. 已完成的最小本地准入

环境沿用Mac fusion，Python3.10/torch2.1.2/torchvision0.16.2。真实官方ResNet18权重从现有Downloads读取，没有下载。

1. **12项CPU合同通过**：实际pin内部decoder只读hook/物理解码（reg_max16/32）、桶fine→部署还原、四边法向及crop往返、早期视觉梯度/权重更新、显式keep精确Identity、独立在线扰动、严格分布置换、稀疏视觉donor类别/场景、CPU评分不查CUDA、训练/推理标记恢复、评分失败后不重训并接续、最后epoch已存但完成标记未写时不重训补发布。
2. **真实完整V10 Identity回放**：600图/60000框，SHA `4740185dd498b7d49db210f8f525d863cd9b6fdddc11183b4eb7ddeee1943e8e`；评分 **.5846211900083598**。完整trace保留**44167个DEIM成员出现项**，同一个原候选的query与簇映射明确；不是R24九选项截断。
3. 真实Train1400小batch前/反向和有限值通过，验证/训练/holdout三个分区donor均可构造；A44167条分布shuffle完整跨场景置换通过。仅工程Smoke，不作R²或提分结论。
4. Python编译与`git diff --check`通过。

记录：`runs/val/mmd-r26-local/{admission,cpu_identity,real_cpu_smoke}.json`及`contracts-release.*.log`（最终12项；此前9/11项日志保留）。原先测试fixture缺少upstream activation符号的失败已修正；稀疏桶就绪错误触发上述事前数据契约修订。未因此开展性能搜索。

## 6. 尚未验证与资源交接

**未验证：** Windows PowerShell实际解析/计划任务、5050吞吐/显存/AMP、完整Best87 hook开关逐值一致、实际600图导出、A新增信息、B域内可学性及条件迁移效果。本地decoder测试执行真实核心定义配轻量attention fixture，不等于全检测器CUDA验收。

GPU总账由全部GPU子进程驻留墙钟保守计费，包含I/O、Smoke、失败和恢复，硬上限**12600秒**；CPU prepare/score/finalize/统计不收费、不检查CUDA。预算建议A≤1800秒、B内部≤3600秒、条件迁移/必要确认预留7200秒；不是三项必须耗满或新增复验授权。实际允许总量内重分配，必要矩阵不删。若正式总吞吐无法容纳完整矩阵，停止并报告，不减epoch/对照来凑预算。

Windows复用`Local\MMD-R5A-GPU`互斥；nvidia-smi只保存诊断，不依据WDDM桌面PID拒绝运行。所有工作负载stdout/stderr直接分别写文件，SSH仅返回启动状态、路径和最终退出码。完整命令、局部恢复及SCP精确拉回见[handoff](MMD_R26_execution_handoff.md)。
