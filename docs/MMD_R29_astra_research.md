# MMD R29 Astra：高分辨率与局部感知推理研究

日期：2026-12-01。**实施准备完成，停在 GPU 授权之前。推荐一次有界验证：Best87 原生 1024 网络上的四窗上下文局部检测（A），以及复用同一窗库的两窗自适应版本（B）。当前没有 R29 检测收益或 GPU Smoke 结果。**

正式最佳 V10 **57.5%** 为用户回报；本轮 Windows CPU 精确重现 H600 **58.4621190008%**。近期58.5%、中期60%、后续65%、挑战70%，比赛截止2026-12-27；这些是正式比赛目标，不能用 H600 数字替代。

## 1. 决策摘要

1. **优先获取新的原图视觉候选。** A/B都重新把原始 RGB 裁片送入完整 Best87 检测器；没有训练质量头、选择旧簇坐标或拟合 H600 排序器。
2. **不把问题简化成漏检。** 38路已完成候选共3,097,495行，在IoU .50/.75/.90/.95分别覆盖4010/3794/2465/1270个GT。完全缺少同类IoU≥.5候选的GT仅18个，但高IoU缺口仍大。因此必须报告“旧池没有的新高精度框”，并证明它们能进入实际top100、提高mAP。
3. **保持亲本原生输入网格，改变原图采样窗口。** 1920×1080→1200×675裁片→1024²，目标在两个轴上的有效输入尺寸均放大1.6倍；保存原生EMA的1024 anchors，不再做R22的1280网格切换。
4. **A作为主方案，B作为成本对照。** A四窗全图覆盖，B两窗不保证全图局部覆盖。B的独立RGB细节通道是待验证启发式，不宣称已经优于候选引导。
5. 只冻结一组窗口、边界规则与接入权重；最多一次8图Smoke和一次H600导出。GPU预算**1小时累计上限**，预估正常完成12–25分钟推理墙钟，另加CPU评分。完成固定矩阵即结案。

## 2. 公共资产与历史结论

已读当前状态、V10冻结JSON、R14资产索引、R4-B切片/尺度实验、R12 RF预处理审计、R20审查、R22高分探针、R23/R25审查、R26执行结论及R27 Astra报告；并核对相应数据、训练、导出和评分实现。

### 2.1 亲本选择与真实尺度

| 亲本/资产 | 训练与推理尺度/模态 | 局部上下文相关事实与本轮定位 |
|---|---|---|
| **DEIMv2 Large Best87 EMA** | Train1400，100轮轨迹中H600 Best87；RGB；训练固定1024；推理PIL square1024、ImageNet归一化、FP32、query-class top300 | 本轮唯一GPU亲本。原生单模比赛54.911%左右、V10强成员。训练含RandomIoUCrop、ZoomOut、Mosaic/MixUp/CopyBlend，为裁片迁移提供合理依据，不能证明裁片泛化 |
| DEIMv2 Final100 EMA | 同上，固定Final100；另有1280缓存 | 纳入已有候选并集；不启动第二checkpoint网格 |
| RF-DETR Medium Final100 / Best50 EMA | 配置resolution1024，RGB；**原生实际为短边目标1024、长边上限1333、按32补齐**；16:9图约750×1333内容，再pad至约768×1344，非1024方图；native FP16 | 有随机resize/crop训练路径，但DINOv2窗口与全局上下文改变仍有风险。Final为V10成员；Best存在H600选轮。历史默认square predict造成严重不一致，不能直接套通用SAHI wrapper |
| RF-DETR Large Final/Best | RGB、100轮、resolution1024、multi_scale=false、square_resize_div_64=false；同原生aspect-preserving入口 | 已完成且纳入并集；R20固定接入未优于V09，名称更大不能作为本轮优先理由 |
| DEIM-D-FINE Large Final100 | RGB、1024 square scale-fill、FP32、原生query-class候选；训练关闭空间multiscale，保留Mosaic/IoUCrop | 有裁剪增强，仍可能依赖上下文。复用已有候选，本轮不扩亲本数量 |
| RT-DETR-L 1400/Full | 相关有效强亲本1024；RGB；RTDETRPredictor用`LetterBox(auto=False, scale_fill=True)`，实际是方形拉伸；导出FP32 | 历史1024/flip/1280均已有；1400候选用于H600，Full生产权重不能当作独立H600验证资产 |
| YOLO11s A/B、R0、R1、B2Long，YOLO26s | A为RGB+IR+Depth七通道，其余所述主路RGB；训练1024，R1为1280；有效推理有1024/1152/1280/1536/flip；YOLO rect保持比例并pad，16:9的1024内容约1024×576 | V10已有R1 **2×2/704**切片；3×3/512为负例。YOLO26 one2many1024已有候选。无需重复同族扩支 |

代码依据：`r15_deimv2.py::{configuration,load_checkpoint}`及pin的`configs/deimv2/deimv2_dinov3_l_coco.yml`、`engine/data/{dataset/coco_dataset.py,transforms/*}`；`r12_rf_native_confirm.py`、`runs/ops/r15-preparation/official_src_rfdetr_datasets_coco.py`；`r11_deim.py::configuration`；`ultralytics/models/rtdetr/predict.py`；`r4b_collect_candidates.py`和`ultralytics/data/multimodal.py`。RF实际尺寸遵循历史原生loader审计，本轮没有重新运行RF模型。

### 2.2 历史尺度实验不是全部失败

- R4-B旧YOLO **2×2**单模36.6408%，比整图弱，但固定旧融合新增约+.2389pp，小/中目标有有限增量，后来进入V10的YOLO部分；说明局部检测应看互补价值。
- **3×3**单模29.6017%，旧融合−.0186pp，AP90−.9000pp、AP95−1.3225pp；保留候选37.5%靠内部接缝，窗口数/截断/上下文问题明确。本轮避免9窗及更激进zoom。
- R1@1408/1536单模均低于1280；1536在已有2×2的强融合上只剩+.0105pp。继续加整图TTA边际低。
- RT双尺度曾有+.343819pp，但CI[−.135963,+.877462]pp、AP90−.221982pp，不能概括成“所有多尺度无效”。
- **R22 Best87@1280**单模−.748pp、替换V10−.613pp；固定新增+.104pp、CI跨零。Final100@1280单模−1.222pp。1280需要重建decoder anchors/valid_mask；原生小目标AP略升，中大目标/高IoU可能下降。
- R23～R27的固定池精修、相对动作、排序及原生定位分布没有可靠生产增量。R26固定分布融合−.059694pp；R27最佳B-N+.111481pp且CI跨零。它们支持停止这些具体实现，不证明RGB/裁片无法增加新候选。

**R29机制差别：** 原生1024token网格、保存anchors、原生归一化全部保留；从较小原图范围提取更细采样，并增加局部query预算。全图负责大目标和完整上下文。代价是物体相对视野、场景先验、候选竞争与置信分布改变，因此仍必须实测；不把1.6倍输入像素线性换算成AP。

## 3. 有界文献与开源实现核查

检索到足以决定实施后即停止；未安装外部库、下载权重或训练。

| 方法/来源 | 核查内容 | 对R29的采用/取舍 |
|---|---|---|
| [SAHI](https://github.com/obss/sahi)，[实际predict源码](https://github.com/obss/sahi/blob/main/sahi/predict.py) | `get_sliced_prediction`支持重叠切片、坐标shift、整图联合、NMS/NMM；默认GREEDYNMM/IOS .5，但低confidence时自动转NMS/IOU，源码说明合并可能使框膨胀 | 借鉴切片、整图补充、恢复坐标。自行实现小适配器，以复用本项目原生DEIM变换并避免低阈值NMM框扩张；不是宣称复制SAHI全部实现 |
| [AutoFocus / SNIPER](https://github.com/mahyarnajibi/SNIPER) | 官方仓库区分GT周围chip训练与推理FocusPixels→FocusChips；推理区域来自学习的类别无关小目标地图，依赖额外分支/旧MXNet栈 | 借鉴coarse-to-fine与上下文chip；本轮不用GT构造推理窗，不增加FocusPixels训练 |
| [GOIS，Neurocomputing 2025](https://github.com/MMUZAMMUL/GOIS) | 核查仓库commit `132c81dda39b0b83c4a639846ef22df89dfcea93`，`my_package/gois_withNMS.py`实际展示固定640/20%网格、conf .25与VisDrone类别映射；所检查文件未见标题所暗示的完整自适应层级/NMS | 不把README大幅提升数字迁移到MMD，不直接接入类别/阈值不兼容的脚本。仅支持“区域预算+局部检测”研究方向 |
| [ASAHI，2026预印本](https://arxiv.org/html/2604.19233v1) | 6/12窗随分辨率调整，含SAF切片微调和Cluster-DIoU-NMS，非纯零训练尺度变更；本轮未核实可运行官方代码 | 采用按原图尺寸定义有限窗数的思路，不照搬6/12窗、SAF或论文性能宣称 |

这些工作提供结构启发；本轮架构选择主要由MMD真实分辨率、已有切片负例、Best87原生接口与CPU诊断决定。

## 4. H600必要CPU诊断

Windows原始RGB/IR/Depth与GT只读；600图、4028GT、364场景。逐图核对原始label与公共truth完全一致，RGB尺寸与公共manifest一致并保存图像SHA。诊断约**52.28秒**，没有完整Oracle、GT框替换、GT排序或新检测器前向。

### 4.1 原图与有效目标尺寸

- 551图：RGB/IR **1920×1080**，Depth **I;16**。
- 49图：RGB/IR **640×360**，Depth文件为**RGB**模式。
- 三模态尺寸对应，无缺失。这里只证明尺寸一致，不能证明像素级配准准确。

按原图`sqrt(w×h)`的32/96像素阈值分组；下表宽/高为各自中位数，不代表同一个实际GT。

| 尺寸组 | GT数 | 原图w/h中位px | Best87整图1024有效w/h中位px | 原生有效短边<16px | A局部有效w/h中位px |
|---|---:|---:|---:|---:|---:|
| 小 | 459 | 20.00 / 29.00 | 11.20 / 33.19 | **331** | 17.92 / 53.10 |
| 中 | 1850 | 50.00 / 63.00 | 27.20 / 61.63 | **258** | 43.52 / 98.61 |
| 大 | 1719 | 167.00 / 214.00 | 89.07 / 202.90 | 0 | 142.51 / 324.65 |

1920图的原图→输入比例：DEIM/RT为x=.5333、y=.9481；YOLO1024约两轴=.5333；RF原生约两轴=.694，受长边1333限制。A裁片相对DEIM整图两轴×1.6，面积×2.56；源图裁片保持原16:9，故方形拉伸比例与原生整图一致。

640图本来已放大到1024，裁400×225再次放大**不会创造新的光学信息**；可能只改善网络目标尺度，也可能放大噪声。冻结实验保留该49图子组，不能事后按GT选择是否裁剪。补充按分辨率的统计保存在`scale_supplement.json`。

### 4.2 漏检与高IoU缺口

计数为“每GT至少一个同类框达到阈值”的**最大IoU覆盖**，不是一对一召回、AP或可部署Oracle。

| 范围/尺寸 | .50 | .75 | .90 | .95 |
|---|---:|---:|---:|---:|
| V10全部 | 3884 | 3059 | 1200 | 440 |
| Best87原始全部 | 3895 | 2964 | 1211 | 491 |
| 38路原始并集全部 | 4010 | 3794 | 2465 | 1270 |
| V10小 | 410 | 220 | 17 | 1 |
| 并集小 | 452 | 369 | 123 | 16 |
| V10中 | 1779 | 1293 | 292 | 53 |
| 并集中 | 1842 | 1737 | 955 | 341 |
| V10大 | 1695 | 1546 | 891 | 386 |
| 并集大 | 1716 | 1688 | 1387 | 913 |

**并集范围透明：** R14的20项train1400资产及12项other_existing_candidates，加R15 DEIMv2/RF Large best/final四项、R22两项1280，共38路，无缺失，精确路径/SHA/行数保存在`diagnostics.json.sources`。包括旧切片、备选RF和负向候选，部分流内容相关/重复；并非假设所有历史checkpoint都已导出。未包含R28、训练内Full权重或未在该白名单中的C2-A等资产；未来“新颖性”结论必须明确相对此38路池，不声称超过所有可能checkpoint。

V10 .5未覆盖144GT（小49/中71/大24）；并集未覆盖18GT（7/8/3）。并集在.75仍缺234个、.90缺1563个。有限预算的现实重点是**新增可用的细定位候选+召回补充**，不是承诺大量全新对象。

### 4.3 定位偏差与裁片可用性

只对V10已有同类IoU≥.5的GT，取最高IoU框描述四边误差，不生成修改后的预测：

| 组 | 四边绝对误差中位px / p90 | 四边有符号均值px（左/上/右/下） |
|---|---:|---|
| 小 | 1.371 / 4.246 | −.450 / −.331 / +.492 / +.384 |
| 中 | 2.129 / 7.669 | −.426 / +.008 / +.098 / −.026 |
| 大 | 3.254 / 13.837 | +.389 / −.113 / −.571 / −.964 |

小框约1–4px边误差可显著影响.90/.95；均值不足以证明共同可校正偏置，本轮不拟合边偏移。

裁片区域完全由图像尺寸/亲本候选/RGB内容预先确定。以下在区域冻结后用GT描述“完整容纳、远离内部边界、尺寸门槛合格”的机会，**不等于检测成功**：

| 组/子集 | A四窗 | B两窗（候选+RGB） | 纯候选引导两窗，仅CPU描述 |
|---|---:|---:|---:|
| 全部小459 | 457 | 426 | 422 |
| 全部中1850 | 1825 | 1639 | 1706 |
| 全部大1719 | 1344 | 1011 | 1034 |
| V10漏检144 | 137 | 131 | 131 |
| Best87漏检133 | 127 | 117 | 119 |
| 38路并集漏检18 | 17 | 16 | 16 |

结论：仅由已有检测选择区域确实会漏掉未检测对象。独立RGB细节通道使区域选择不完全依赖候选，但**本次CPU机会计数没有证明它改善全未检目标覆盖**，中目标容纳反而比纯候选两窗少。保持B为固定成本对照，不据此调整细节权重。A保留无候选情况下的空间覆盖；边界规则仍使一个并集全未检GT无法在局部完整进入，整图路径保留。

## 5. 冻结的最小架构

配置：`r29_astra_protocol.json`，SHA256：

`8af7bb2f37e625681ed01fc88ba375d30e5fc6f095b7fd1a49a4d60647ab0df7`

窗口计划：`runs/research/mmd-r29-astra/plan.json`，SHA256：

`974e377cb78e49d56cbb11001fa437309e02389f3645ec4043a9734147fb703b`

### A：原生网格、上下文四窗检测（主方案）

- 亲本：冻结DEIMv2 Large Best87 EMA；checkpoint SHA `9c07f225367b47120a10c93e588d62f496ebe439d42cd519a017e26293c71eb3`，EMA SHA `f15d4e7bccc5dde9ba8241b831c1d634e4b89f91d3f8880506618fcbc4cdbfa5`。
- 窗宽/高=`ceil(original×.625)`。四窗贴四角：1920图窗口1200×675，起点x∈{0,720}、y∈{0,405}；640图400×225，x∈{0,240}、y∈{0,135}。
- 两轴重叠均**40%窗口宽高**；覆盖整个源图，总源像素读取面积约1.5625倍。每个网络输入均1024²，所以**局部前向成本是4倍整图前向**，不能用1.5625冒称推理倍数。
- 从原始PIL RGB直接crop，复用官方Resize/ConvertPILImage/Normalize，不先缩整图再切、不用超分辨率重建。batch1、FP32、eval、300query×12类原生top300。
- 保留较宽上下文；不对每个已有框紧裁，局部可以发现不依赖原有候选的新对象。

### B：固定两窗预算的双来源选择（成本对照）

- 候选通道：只用冻结Best87整图候选，score≥.05、1024等效`sqrt(w×h)<96`，按候选分数与在窗内的中心性累加需求，选最高需求窗。无合格候选则按RGB细节选。
- 内容通道：每个原图窗转灰度并缩至128×72，以横纵绝对梯度均值作为细节分数；从剩余三窗选最高者。它不是学习的objectness，纹理/水面等背景也可能被选中。
- 同分按固定窗索引；最多且恰好两窗。无GT输入、无H600拟合阈值、无增加第三窗兜底。
- 研究阶段从A四窗缓存取出B所选两窗，不再跑B，避免重复GPU。报告同时列出实际研究总费用和B部署所需1200局部前向成本；缓存复用不等于B部署零成本。

### 坐标、边界、置信与关联

1. 原生postprocessor以裁片`[width,height]`返回裁片像素xyxy；先裁到裁片有效范围，再加整数起点，最后除完整图w/h。保存每窗raw300、被保留行、拒绝原因及单次计时。
2. **自然图边保留；人工切片边严格处理。** 框碰到距人工边≤8个网络输入像素对应的原图带即拒绝。1920图约9.375px横/5.273px纵；640图3.125/1.758px。局部框任一轴超过窗口对应轴60%亦拒绝，减少大目标截断块。没有用GT判断边界。
3. local confidence≥.001；分数不校准、不按尺寸重权。跨窗同类hard NMS .70，保持被选框原始坐标/分数；先聚为一个局部家族，四窗不分别算四票。
4. 单亲本整图+局部使用同类NMS .70，直接检验新图像信息，不通过WBF权重搜索解释收益。
5. 接入V10仅增加**一个权重2的局部家族**；原YOLO3.5/RT2/旧DEIM2/RF4/Best87整图4、原成员次序和NMS均保留。标准WBF .75/avg/no-overflow，总17.5；无对应簇的局部框可形成新簇。原分数阈值和全图top100沿用公共实现。**这是研究候选配方，不修改`mmd_r20_v10.json`。**
6. WBF只是固定生产接入口；核心证据必须先来自局部原始候选新颖性及无WBF的FullLocal对照。权重2不是H600最优值，没有备用权重列表。固定接入失败则停止此实现，不用调权“救分”。

## 6. 模态尺度适应与上下文风险

- RGB强亲本有完备原生导出链，因此首轮只对RGB增加高细节分支。全图V10已有RGBDT成员，局部RGB与原多模态候选可在固定接入口互补。
- 原始IR都是三通道RGB模式，不可未经验证当作复制灰度；读取七通道时实际顺序是visible BGR(3)、infrared BGR(3)、depth(1)，见`ultralytics/data/multimodal.py`。未来多模态裁片必须共享整数窗口，保持已训练通道/色序。
- 551张Depth为uint16，旧loader用`>>8`转uint8；49张Depth为RGB再灰度。提高空间尺度不能恢复已丢弃的低8位，也不能证明更多深度纹理有效。R11的边缘偏移诊断不足以确认配准，不能据此warp。
- DEIM/旧DEIM的Mosaic、IoUCrop提供局部训练先验；RF也有crop路径，RT/YOLO有各自增强。但没有直接量化哪个亲本更耐上下文缺失。DINO全局语义、物体完整性、长尾类与模态误差都可能使局部置信失真。A的大窗口和整图保留是工程选择，不是已验证的风险消除。

## 7. 冻结GPU矩阵与证据标准

| 实验ID | 输入候选 | 目的 |
|---|---|---|
| V10 | 已冻结top100 | 精确Identity及所有增量基准 |
| Full | Best87整图1024，原native缓存；GPU逐图重演校验 | 原始整图亲本基准 |
| Local-A / Local-B | 仅四窗/所选两窗→NMS→top100 | 局部真实检测能力、大目标上下文损失 |
| FullLocal-A / FullLocal-B | 整图+对应局部→NMS→top100 | 新图像候选对亲本的实际互补，无WBF |
| V10Local-A / V10Local-B | 固定增加一个局部家族 | 相对强冻结生产代理的最终增量 |

共8行，B不增加GPU前向。Smoke使用SHA排序选8图，强制两种原始尺寸有代表，不按GT/难例效果选图。每图整图1次+局部4次，40前向。正式600图每图同样5次，总3000前向；整图control保留逐图类别/顺序，框差<.01px、score差<1e−5，不能放宽控制以隐藏preprocess错误。

正式评价脚本输出：

- 统一比赛mAP50–95、AP50/75/90/95、逐类AP、面积限制指标；明确后者非标准COCO APs/m/l。
- 相对V10和38路原始并集，IoU .50/.75/.90/.95新覆盖GT数；新增后是否在V10联合top100仍覆盖；小/中/大分组，区分几何候选与实际AP。
- NMS前后GT相关重复机会、背景/低IoU框量；人工边界拒绝框的同类IoU覆盖，不能把拒绝总数全称误检。
- 364场景、300次配对bootstrap，seed20261124；五个固定GroupKFold场景子集；公共加权评分器与原评分器五项指标误差<1e−12。按prediction插入次序构建抽样索引，避免场景权重错位。
- 每窗同步前向时间、reserved/allocated、总推理墙钟、A/B局部额外分钟及每分钟mAP增量。

## 8. 工程验收与执行命令

### 已完成的CPU验收

- Windows `prepare-cpu01`：退出0，600图/4028原始GT/38候选流读取与SHA核查，52.28秒；V10评分精确一致。
- Mac已有fusion环境与Windows fusion环境：**8项CPU合同通过**。覆盖手算坐标、奇数尺寸/空间覆盖、自然/人工边界、类内NMS、无GT区域选择、raw过滤/类别错配拒绝、未授权GPU入口拒绝。
- Windows `preflight-final04`：退出0；真实Best87 checkpoint SHA、完整EMA指纹严格一致；8图原生loader与无GT图像适配器逐元素相同；32个真实裁片张量合法；CPU postprocessor尺寸顺序验证通过。**无检测器forward、无CUDA/MPS查询/初始化。**
- Windows `verify_scoring-scoring01`：退出0；完整600图V10从原成员逐框回放相同，五项评分与配对统计准备一致；面积限制评分重现34.803359/47.055200/75.702876%。
- Windows `fixture_check-fixture01`：退出0；完整评价器在隔离的`cpu-fixture/`通过空局部候选合同，8行矩阵、统计、准入门槛和FullLocal空局部身份路径均通过。`evaluation_contract.json`标记`synthetic_fixture=true`与`not_detector_evidence=true`，绝不是真实局部检测结果。
- 部署只同步R29白名单文件至`C:/Users/96451/projects/mmd`；所有产物、日志、source manifest均在`runs/research/mmd-r29-astra/`，已有`.gitignore`的`runs/`覆盖。

**保留的工程失败：** 初次SFTP传输60秒超时，改`scp -O`成功；Mac系统python无numpy，改用已有fusion环境；PowerShell5对native stderr在`ErrorActionPreference=Stop`下将正常unittest输出当异常，改为`Start-Process`直接分别重定向；preflight传相对run路径与原绝对effective_config不一致，改resolve后严格匹配。均为工程修复，未改模型/裁片参数，原日志保留。Luna只读配置核查委派因provider认证失败，未执行；本报告核查由当前Astra完成。

### 实际命令：仅在用户授权且R28串行完成后

Mac发起前台SSH，工作负载stdout/stderr直接落独立文件，SSH只返回退出码与路径。以下GPU命令**尚未执行**：

```zsh
# 1. 原机GPU Smoke（显式授权后）
ssh -o BatchMode=yes tianxuan 'powershell -NoProfile -ExecutionPolicy Bypass -File C:/Users/96451/projects/mmd/r29_astra_run.ps1 -Phase smoke -Attempt gpu-smoke01 -AuthorizeGpu'

# 2. Smoke成功且资源/控制一致后，正式H600；不是正式比赛提交
ssh -o BatchMode=yes tianxuan 'powershell -NoProfile -ExecutionPolicy Bypass -File C:/Users/96451/projects/mmd/r29_astra_run.ps1 -Phase infer -Attempt h600-01 -AuthorizeGpu'

# 3. CPU固定矩阵、真实评分与配对统计
ssh -o BatchMode=yes tianxuan 'powershell -NoProfile -ExecutionPolicy Bypass -File C:/Users/96451/projects/mmd/r29_astra_run.ps1 -Phase evaluate -Attempt score01'
```

Windows本机对应：`powershell -NoProfile -ExecutionPolicy Bypass -File .\r29_astra_run.ps1 -Phase smoke -Attempt gpu-smoke01 -AuthorizeGpu`，再分别`infer`、`evaluate`。

启动器使用既有共享`Local\MMD-R5A-GPU` mutex、拒绝其他Python工作负载与Running的R28任务，不等待、不抢占；`-AuthorizeGpu`必须代表实际用户授权。Python直调亦要求`--authorize-gpu`并检查其他Python进程。当前没有注册GPU计划任务；这些是前台SSH命令，不宣称已验证断线保持。

正式运行逐图原子缓存；重启新Attempt会核对源码、配置、计划身份后复用已完成分片。失败日志不覆盖；异常正常退出时间记入`gpu_budget.json`，崩溃留下未完成attempt时拒绝自动恢复，先核算已耗预算。新结果完成后拒绝覆盖最终evaluation。

CPU复核入口：`-Phase contracts`、`-Phase preflight`、`-Phase verify_scoring`；使用新的Attempt日志名。已完成prepare/fixture拒绝覆盖，不为重复验收重跑诊断。

## 9. 资源预算、准入与停止条件

### 资源估计（未当作R29实测）

历史同机8GB RTX5050 Laptop的Best87@1280单次前向+后处理约349ms、reserved616MiB（R22）。1024单次成本不简单按面积线性缩放，本轮规划取**.20–.40秒/次**：

| 项目 | 前向数 | 预计GPU前向/后处理 | 备注 |
|---|---:|---:|---|
| Smoke | 40 | 8–16秒 | 加模型校验/加载/读写预计1–3分钟 |
| 正式整图control | 600 | 2–4分钟 | 已有缓存，新增计算用于严格对照 |
| A局部 | 2400 | 8–16分钟 | 核心新增成本 |
| B局部独立部署等效 | 1200 | 4–8分钟 | 本研究由A缓存复用 |
| 正式本轮总计 | 3000 | 10–20分钟 | 端到端预估12–25分钟，另CPU评分约1–5分钟 |

- batch1只驻留一个模型/裁片；预估allocator reserved **.5–1.5GiB**、含CUDA上下文设备占用约1–2.5GiB；必须由Smoke实测。冻结reserved上限4GiB，OOM即停止，不自动AMP/batch/尺寸回退。
- GPU相关阶段累计墙钟预算3600秒，含Smoke/模型加载/失败/恢复；每次前向前检查，最多当前不可中断前向的微小超额。Smoke完成须据实测总时间预测剩余预算，无法容纳则停止申请，不擅自扩时。
- CPU数值线程2、数据worker0；预计内存1–3GiB、checkpoint加载可能更高；已有Windows约16GB。无需新依赖、训练数据或checkpoint下载。候选分片/日志预留约0.2–0.5GB磁盘。

### 准入门槛（GPU结果前冻结）

A为主，B独立报告，两者不叠加；各自只有同时满足以下条件才可请求下一阶段生产审核：

1. V10联合mAP50–95 **≥+.30pp**，300次场景CI下界>0。
2. 局部NMS后至少新增**10个旧38路池在IoU .75没有的GT覆盖**；报告这些新框有多少在最终联合仍存活，不能只凭WBF排序变化称“新视觉有效”。
3. 最终联合小+中目标在.75覆盖相对V10净增≥10；逐类至少3类正向、5个场景子集至少4个正向。
4. AP90/AP95任一CI上界<0，或两者点值同时下降，拒绝。原始重复/边界低质量候选显著增多且不能转化成AP，停止。
5. 控制身份、数值有限、坐标、日志、预算全部通过。满足研究门槛仍需单独授权生产；不自动访问Test1000或生成正式提交候选。

若B在正式结果相对A掉点>.10pp，或丢掉A一半以上新颖.75覆盖，则不为2窗省时牺牲本轮效果；只保留A是否达标的决定。若A/B均不达标，封存该零训练局部方案，不扩大窗口/overlap/权重搜索，不立即换RF或重训亲本。

**立即停止条件：** 授权缺失/R28未完成、Smoke控制失败、OOM/显存超限、预算不足、输入SHA变化；或固定正式矩阵完成。工程修复必须保留失败证据和原参数。一次阴性结果只否定本冻结实现，不否定SAHI、可训练局部检测或其他模态一般有效性。

## 10. 交付文件及证据边界

- `r29_astra_protocol.json`：冻结方案与门槛。
- `r29_astra_core.py`：GT-free窗口/选择、坐标、边界、NMS。
- `r29_astra_cpu.py`：原图/尺度诊断、固定矩阵评分、场景统计、Identity和隔离fixture检查。
- `r29_astra_infer.py`：真实checkpoint/官方transform CPU验收、授权后Smoke/H600推理、分片恢复与预算。
- `r29_astra_contracts.py`：8项实质CPU合同。
- `r29_astra_run.ps1`：Windows独立日志/退出码、串行GPU入口。
- `r29_astra_audit.py`：交付身份/公共输入只读核验及轻量证据打包。
- 本报告；本地及Windows `runs/research/mmd-r29-astra/`的diagnostics/objects/plan、preflight、contracts、scoring/evaluation合同、原始失败/成功日志和delivery manifest。

历史H600反复选择、Best87选轮、Train1400/H600共享232场景风险保留；本轮无H600监督拟合，但设计受历史诊断影响，不能称独立盲测。bootstrap只描述固定预测条件不确定性。原始候选最大IoU不能替代实际比赛AP，局部有效像素增加也不保证新语义信息可被识别。

**本轮只交付准备状态。尚未验证：CUDA实测吞吐/显存、局部新候选数量、A/B真实AP、线上泛化。当前停止等待用户GPU授权，并与R28正式训练串行。**
