# 公开资料审查 A｜Air-0000 的 CSSP / ABC：哪一部分值得迁移？

2026-12-16 · 只读评审，非训练许可。仅核查公开规则、源码和研究记录，不以对方测试信息作证，不下载权重、预测、数据、提交包或完整 Git 历史。不改变历史结论或实际队列。

**投资建议：不单独排期复制 V30。先看 DC 差分卷积的独立对照。** Air 证实了一个能接入 HGNetv2 的浅层局部调制设计；它没有证明中心环绕、跨模态差分或门控各自贡献了多少，更未在本项目证明增益。可保留一个判别问题：局部调制所用的信息究竟来自 IR，还是 RGB 本身也能提供的纹理和背景对比？只有能与 DC 区分这一问题时，才值得再次送审。

## 1. 先确认数据和规则的适用范围

- [AIC 2026 原赛题 §三、四、六、十一、十四](https://www.aicomp.cn/tracks/tracks-1/3700.html) 是城市 12 类 RGB/IR/Depth 检测，训练 2,000 组，初赛、复赛、半决赛各为不同的 1,000 组；十档 IoU、101 点插值。该赛题允许 ImageNet、COCO、Objects365 等公开预训练，禁止私自增加外部训练数据、预训练数据与测试重合、在线训练推理服务和简单多模型投票/平均。这里是**外部赛题约束**，并不替代本场校赛规则。
- [本项目公开上游目录与通道](https://github.com/Hongyao-Chen/MMD_baseline/blob/120b08d8f223faafbcfe1e3c078d6097512bf6de/README.md#L71-L102)和[类别表](https://github.com/Hongyao-Chen/MMD_baseline/blob/120b08d8f223faafbcfe1e3c078d6097512bf6de/ultralytics/cfg/datasets/multimodal.yaml#L10-L22)与其模态、数量级和类序相符。[Air 自报](https://github.com/Air-0000/AIC2026-multimodal-detection/blob/984c1bd7106d749510f6d839d0b29c87dd31ca69/README.md#L23)原训练集 14,432 框；[该队另有原标、补标及失败记录](https://github.com/Air-0000/AIC2026-multimodal-detection/blob/984c1bd7106d749510f6d839d0b29c87dd31ca69/docs/MODEL_RECORDS.md#L1005-L1018)。找不到两边同版本的完整训练图和原标配对内容哈希，**不能证明数据版本相同、图像尺寸一一对应、标注一致或外部验证独立**。外部记录属作者自述，不是本项目复现或公证。不得借测试样本比对版本。
- 只将**来源、许可、训练谱系及不重叠条件可核验**的通用模型纳入备选。外部公开预训练与直接采用其他队伍竞赛微调件并非同一问题。未发现 Air 仓库顶层或该模块的明确再利用许可，未见可靠的 Gitee 分发授权；[公开可见本身不等于可复制改编](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository)。不复制其代码，不使用其权重。原论文作者仓库 [MODA（Apache-2.0）](https://github.com/shuaihao-han/MODA)、[ABC（MIT）](https://github.com/PANPEIWEN/ABC) 许可仅按各自覆盖范围解释。

## 2. 同名不等于同一机制

| 证据 | 可确认的含义 | 不能推出 |
|---|---|---|
| [Air 账本训练表](https://github.com/Air-0000/AIC2026-multimodal-detection/blob/984c1bd7106d749510f6d839d0b29c87dd31ca69/docs/MODEL_RECORDS.md#L26-L35)及[总述](https://github.com/Air-0000/AIC2026-multimodal-detection/blob/984c1bd7106d749510f6d839d0b29c87dd31ca69/docs/MODEL_RECORDS.md#L1026-L1048) | fast8ep 的 epoch 7 记为 mAP 58.24、AP50 87.44；总述另称 2.5K、V29 C5 峰值 58.08。 | 差 0.16 pp 不是模块净增量；没有同亲本、等额再训的开关对照，亦无 CSSP 与 ABC 分项配对。 |
| [同名启动脚本](https://github.com/Air-0000/AIC2026-multimodal-detection/blob/4d71413d8f8ef508af3866cfecfe0e21e5e17baf/scripts/train/run_sovereign_v30_cssp_fast8ep.sh#L16-L40)、[配置](https://github.com/Air-0000/AIC2026-multimodal-detection/blob/4d71413d8f8ef508af3866cfecfe0e21e5e17baf/vendor/DEIMv2/configs/deimv2/sovereign_v30_cssp_fast8ep.yml#L16-L52)、[验证变换](https://github.com/Air-0000/AIC2026-multimodal-detection/blob/4d71413d8f8ef508af3866cfecfe0e21e5e17baf/vendor/DEIMv2/configs/deimv2/sovereign_v30_cssp_fast8ep.yml#L171-L192) | 脚本从 V28 disparity awakening 2048 的 best_stg1 起跑，seed 42，训练 8 轮；文件中的验证 resize 为 576×1024。还启用 DCDA、DOG、3D-Lift、浅层边缘和其他机制。 | 无该运行的完整生效配置、亲本哈希、原生评测回执，不能断言实际运行尺寸就是配置值。 |
| [另一个启动脚本](https://github.com/Air-0000/AIC2026-multimodal-detection/blob/4d71413d8f8ef508af3866cfecfe0e21e5e17baf/scripts/train/run_sovereign_v30_v29peak_tuning_ailab40.sh#L15-L45)与[其配置](https://github.com/Air-0000/AIC2026-multimodal-detection/blob/4d71413d8f8ef508af3866cfecfe0e21e5e17baf/vendor/DEIMv2/configs/deimv2/sovereign_v30_cssp_v29peak_2560.yml#L1-L29) | V29 peak + 1440×2560 是**不同输出目录**的独立路径。 | 不得用后者替前者补全训练谱系。 |
| [切分实现](https://github.com/Air-0000/AIC2026-multimodal-detection/blob/984c1bd7106d749510f6d839d0b29c87dd31ca69/scripts/prep/prepare_dataset.py#L34-L50) | 将图像按文件名排序后以 seed 42 随机切 200 验证、其余训练。 | 不是场景隔离；未能核定每次训练、补标亲本均未见验证图。 |
| [V33 失败记录](https://github.com/Air-0000/AIC2026-multimodal-detection/blob/984c1bd7106d749510f6d839d0b29c87dd31ca69/docs/MODEL_RECORDS.md#L1147-L1157) | 另一差分分支短训后，小目标 AP 上升而其自身总 mAP 36.9→26.7；背景纹理和类别损伤需审计。 | 不是 V30 的分项反证；原点也不能与 58.24 拼接。 |

**接入点。** [骨干实现](https://github.com/Air-0000/AIC2026-multimodal-detection/blob/4d71413d8f8ef508af3866cfecfe0e21e5e17baf/vendor/DEIMv2/engine/backbone/hgnetv2_mm.py#L472-L512)在 stage 0、stride 4 用 IR c2（stride 8）上采样，与已有浅层纹理处理后的主流融合；后续 stage 2/3 的注入是另一条路径。固定 resize 不是几何配准。按[B5 通道表](https://github.com/Air-0000/AIC2026-multimodal-detection/blob/4d71413d8f8ef508af3866cfecfe0e21e5e17baf/vendor/DEIMv2/engine/backbone/hgnetv2.py#L535-L544)和[构造参数](https://github.com/Air-0000/AIC2026-multimodal-detection/blob/4d71413d8f8ef508af3866cfecfe0e21e5e17baf/vendor/DEIMv2/engine/backbone/hgnetv2_mm.py#L401-L408)，128/128→128、中间 64 的模块理论参数量 64,996；30,244 只对应 64/64→64 合成例。这里是公式计数，非设备实测。

**实际代数。** [CSSP](https://github.com/Air-0000/AIC2026-multimodal-detection/blob/984c1bd7106d749510f6d839d0b29c87dd31ca69/vendor/DEIMv2/engine/backbone/cssp_module.py#L54-L141)在投影域拼接 RGB、IR 和二者的绝对差，经 SE，再由普通和膨胀的 3×3 深度卷积并行估计空间显著性；残差标量 γ 从 0 开始。绝对差也能响应尺度失配、配准误差或 RGB 纹理复制。[ABC](https://github.com/Air-0000/AIC2026-multimodal-detection/blob/984c1bd7106d749510f6d839d0b29c87dd31ca69/vendor/DEIMv2/engine/backbone/cssp_module.py#L144-L213)才包含中心环绕：可学习 5×5 逐通道核，其初始系数和为 0.64，不是零直流响应的纯高通；接 BN/GELU、1×1 卷积和 sigmoid，最后由 α 从 0 开始乘回特征。它不估计偏移场。两路同时零初始化时，首步主检测损失可先更新门标量，内部权重未必收到有效梯度。[合成测试](https://github.com/Air-0000/AIC2026-multimodal-detection/blob/984c1bd7106d749510f6d839d0b29c87dd31ca69/scripts/diagnostics/test_cssp_module.py#L29-L87)另加掩码和到损失，仅排查已有梯度的非有限值，不能证明真实检测路径多步更新，也不是 5050 的时延回执。

**原作区分。** [MODA / OSSDet 原文式 1–4、表 5–7](https://arxiv.org/pdf/2512.09489)使用高层特征谱空交互矩阵；八波段航拍旋转框任务中，单加 CSSP 报告 40.9→41.4 mAP、AP75 均 44.1，不能给 Air 浅层绝对差背书。[ABC 原文](https://arxiv.org/abs/2303.10321)是红外小目标分割的 CLFT / UCDC，不是上述 5×5 门。原作者许可也不会沿同名引用自动覆盖第三方改写。

## 3. 更值得复用的反证及输入合同

- [clean-v1 另一个亲本的同权重条件测试](https://github.com/Air-0000/AIC2026-multimodal-detection/blob/984c1bd7106d749510f6d839d0b29c87dd31ca69/docs/MODEL_RECORDS.md#L2294-L2318)报告 200 图移除 IR 的 mAP 差 −1.10 pp，95% 区间 [−2.54, −0.06]；移除 Depth 为 −0.12 [−0.49, +0.24]。这是推理依赖，不是额外训练收益或 V30 消融。其零初始化残差层 LR 为 IR stem 的 1/20；后续多因素 pilot 未训练。审查我们自己的实际参数组、任务梯度与门激活比照搬模块更优先。
- [其训练图来源审计](https://github.com/Air-0000/AIC2026-multimodal-detection/blob/984c1bd7106d749510f6d839d0b29c87dd31ca69/docs/MODEL_RECORDS.md#L2323-L2339)在 948 张所属组发现高频 RGB 复制迹象，另有 937 个框红外覆盖不足 90%。热斑偏移统计限于对比充分的孤立目标，不能视作全域标定误差；相关性也不等于逐图证实 RGB 混入。比例不得移植到本项目。
- AIC §四给出单通道 16 位毫米、约 0.3–20 m，0 或过小无效。[Air 源审计](https://github.com/Air-0000/AIC2026-multimodal-detection/blob/984c1bd7106d749510f6d839d0b29c87dd31ca69/docs/02_collaboration_and_specs/CLEAN_BASELINE.md#L53-L55)却有 1,851 张 I;16 和 149 张 RGB JPEG；[读取端](https://github.com/Air-0000/AIC2026-multimodal-detection/blob/984c1bd7106d749510f6d839d0b29c87dd31ca69/vendor/DEIMv2/engine/data/dataset/coco_dataset_mm.py#L120-L145)前者除以 19,999、后者均值除以 255。[本项目公开上游](https://github.com/Hongyao-Chen/MMD_baseline/blob/120b08d8f223faafbcfe1e3c078d6097512bf6de/ultralytics/data/multimodal.py#L23-L49)走另一条路：彩色深度转灰，uint16 右移 8 位。若原值是毫米，则后者每档 256 mm，0–19,999 只剩 79 档。这不是当前所有科研分支的实际预处理证明。不要将 JPEG 亮度当米制深度或反投影；仅在来源和位深证实后讨论原码、独立有效掩码及仅用有效邻域的重采样，不通过插值填补不存在的深度。

## 4. 候选 CS-IR，仅备查，不建议现在单独投资

**判别问题：**在原 IR 路径已存在时，让本地对比调制读取 IR，能否超过读取同图 RGB 亮度的等容量调制？这比“加一个层是否有益”更能排除背景细节或容量解释。若 DC 已经回答相同问题或没有独立热信息依据，则不再加实验。

- 备选母体为现有 A-only 的 CF-MRC realA 固定终点。正式送审前核对权重、通道、stride、训练场景及 B700 全量预测身份；缺合格接口即停。保留原 RGB 和 IR 两条输入及所有主干，冻结母体参数及 BN 统计。仅在既有 IR 分支投影前，以同一中心与环带的归一化差值产生零残差局部门，两臂只更换门的输入（真实 IR 或 RGB 亮度）；不改原有 IR 内容，不增加来源票。若 DC 成立，须重新论证这项门控相比其增量，不能凭两份单项结果叠加。
- 两臂同种子、采样、增强与原生损失，各 700 次有效更新，首 20 步计入预算；核对原生恒等起点、后续检测梯度及实际更新、吞吐外推、无效 IR 区域行为。冻结门的具体算式、学习率、数据管线、原席替换、评分器和统计脚本是另行申请的前提，当前不是正式可运行协议。
- 只用 A 侧训练、B700 开发评价，单模与同槽三族池均报完整 AP、误检、独有严格命中及损伤。建议池 mAP50–95 相对旧亲本与等容量 RGB 门均至少 +0.10 pp，两个 97.5% 场景配对区间下界均大于零，各自 ≥4/5 折正向。AP90/95 退化作风险账，不单独否决整体正向结果。未过即停，通过也须另审独立确认。
- **费用只是估算。** 借既有 5050 相近路径约 0.595 秒/更新、0.104 秒/图，2×700 步加 2×700 图约 16.3 GPU 分钟；加 20% 约 19.6 分钟，留启动和内存差异后建议硬限 GPU 23 分钟、CPU 32 核分钟、墙钟 40 分钟、主存 7 GiB、CUDA reserved 4.5 GiB、新盘 1 GiB、无 swap，前 20 步不满足即停。CPU/内存为建议上限，非实测。未证明机制独立，不申请长训。
- 工程可接入、B700 开发筛查通过、成熟池或线上受益是三个不同判断。本轮未改变任何实验和生产配置，未进行任何模型计算。
