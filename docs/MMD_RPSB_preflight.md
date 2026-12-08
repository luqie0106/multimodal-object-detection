# RPSB-minimal 架构预研与 CPU 准入

状态：**RPSB-minimal 合成 CPU 前向/反向准入通过；真实数据、真实检测 loss、optimizer update 和 GPU 显存准入尚未完成。** 当前结果不把合成小图前向等同真实训练准入，也不把 RPSB 定为下一轮正式主线。

## 决策边界

R46 仅支持把预训练 IR 语义支路列为有界候选，尚未证明语义缺失是当前瓶颈。此次按用户给定的 RPSB-minimal 约束准备：保留真实 RGB-only DEIMv2 母体，在其已更新 DINOv3 trunk 上共享冻结权重，给 IR 一份独立可训练 patch embedding，再用 stride 8/16/32 的有界采样残差接入 RGB 特征。当前 checkout 没有找到一份可逐项比对的 Claude RPSB 完整方案，因此本交付只称 **RPSB-minimal**；不声称复现完整方案。

本轮代码位于 [research/rpsb/model.py](../research/rpsb/model.py) 与 [CPU 准入入口](../research/rpsb/preflight.py)。它只提供架构小模块，不改现有生产模型或训练配方。完整方案里的层5/8低秩桥、register-token通信、顶部解冻、辅助检测头、蒸馏和模态Dropout均未接入。

## RGB 母体与真实接口

母体固定为 R38-C3 的 DEIMv2-X RGB-only Final100 EMA：`runs/ops/r38-c3/train/final100-ema.pth`，205,185,605 字节，SHA256 `cb8e887c7579c86ac440701591efd98abe182de867f286fae692eb06d43841be`。checkpoint 的 complete receipt 绑定相同 SHA、Train1400、Final100；H600与训练图像隔离。母体来自固定25%槽位、0.625裁片的 R38-C3 配方，因此它不是纯全图训练控制。详见 [R38 GPU执行记录](MMD_R38_gpu_execution.md)、[R38最终评价](MMD_R38_Round8_production_decision.md) 与 [R38生产来源清单](../research/r38_round8/production_sources.json)。

母体配置实际使用 `DINOv3STAs(name=dinov3_vits16plus)`。固定上游 DEIMv2 源码对应的接口是：DINOv3-S+，embedding 384、12个block、6头、patch16、4个 storage/register tokens，语义 tap `[5,8,11]`；三组 patch token 经同一 norm、去除 CLS 和4个 storage tokens，再插值成 stride 8/16/32 的特征图。RGB输出通道、taps和patch维度在入口从已加载母体/config读取，代码不把 L 配置的224通道或 tap 固定写成通用合同。

RPSB分支持有母体 DINOv3 trunk 的弱引用，因此不会在新模块 state_dict 再存一份backbone；IR patch embedding 是从母体 checkpoint 里的 patch embedding 复制出的独立可训练参数。母体checkpoint已经历DEIMv2 COCO初始化及R38 MMD训练，故这份复制权重是**MMD更新后的母体权重**，不是未改动的DINOv3自监督原始权重。冻结共享block时仍需让IR输入图穿过这些运算以求patch embedding梯度；如果用 `no_grad` 包住整段IR语义前向，patch embedding梯度会被截断。代码只冻结共享trunk参数，未声称整个RGB D-FINE/DEIM母体都被冻结；母体其余STA、projection、encoder和decoder是否训练属于正式配方选择，本次没有启动训练。

## 最小融合与数值语义

三尺度各有一个 `1×1` 语义投影，将DINOv3维度映射到RGB母体特征通道；没有另加大型IR STA或独立检测头。复用R46四点、80原图像素上限的采样构型，并保留偏移位置读取有效区的语义。投影weight/bias初始化为0，gate bias初始化为2，因此初始融合特征应逐值等于RGB母体。

融合使用R46确认过的有效区bias修正：`W·sum(w·v·f) + b·sum(w·v)`。其中 `v` 是在各偏移采样点读取的有效权重，`w` 是四点softmax权重。无效点不会通过projection bias产生残差。

IR和RGB输入均按母体unit-range输入约定处理。当前最小假设是对3通道IR也应用同一组ImageNet mean/std；有效像素mask仍从归一化前的原始IR生成。这是待真实数据链路核实的候选预处理，不能由合成输入证明适用。

代码核查发现原准入说明把第一遍 loss 错写成检测 head loss。`research/rpsb/preflight.py` 实际先在 `torch.no_grad()` 下计算融合前后两次检测 head 输出，只检查零残差输出与 RGB 母体逐张量相等；真正的第一次 backward 则只计算 `sum(feature.float().square().mean() for feature in bridge(...))`，没有调用 `DEIMCriterion` 或任何真实标签。零初始化 projection 因此拿到梯度，而 IR patch embedding 梯度为零，符合零残差初始化下该步的路径屏蔽现象。第二次 backward 也不是 optimizer 第二步：它对 IR 语义图经过三个语义 projection 后乘固定非均匀 `linspace` 探针，构造人工目标，单独检查 patch embedding 的 autograd 路径。该次非零梯度证明梯度可以穿过共享冻结 trunk，但不证明真实检测 loss 会提供同样方向或幅度的梯度。过程未创建 optimizer、未执行 `step`，母体与 bridge 参数前后 SHA 相同。

## 参数、计算与8GB风险估算

按当前R38-X接口（384维DINO、256通道RGB特征、三尺度、4个采样点、mid=32）静态计数：IR patch embedding约295,296参数；三个 `384→256` 投影约295,680；三组采样融合约316,263；合计约 **907,239个新增可训练参数**。这些权重远小于模型激活规模。CPU准入JSON会另记母体与桥接的实际 `numel` 和增幅。

1024输入有4096个patch token，加CLS和4个storage tokens，共4101 token。按S+实际SwiGLU中间宽度1536估算，DINOv3单图一次前向约 **545 GFLOPs**（含patch embedding，MAC按2 FLOPs计；不含STA、DEIM编码器/decoder、grid sampling等）。RPSB要额外运行一次IR trunk，并为trainable IR patch embedding回传输入梯度；该新增分支的前向加反向成本粗估约1.1 TFLOPs/图。实际数取决于batch、dtype和GPU attention backend，此处是解析估值。

激活规模另估如下，均为每张1024图、未含batch维：4101×384个token元素约1.575M，单个hidden-state张量FP32约6.0MiB、BF16约3.0MiB；Q/K/V合计约4.725M元素，即FP32约18.0MiB、BF16约9.0MiB。SwiGLU的两个1536宽分支与逐元素门控结果各约6.0MiB（BF16）/12.0MiB（FP32），合计约18/36MiB。若把token残差、QKV和门控前后张量按每层约30–45MiB（BF16）粗略计入，12层、batch2的主干前向/反向激活约0.7–1.1GiB；FP32约1.4–2.2GiB。此估算不含DEIM的其他激活、workspace、allocator碎片，也不假设所有中间张量都同时驻留，不能作为显存峰值承诺。

若将每层注意力分数矩阵物化为 `[batch, heads, N, N]`，`heads=6,N=4101`时每图每层约1.009亿元素：BF16约192MiB、FP32约385MiB；batch2、12层的理论总量分别约4.5GiB和9.0GiB。DINOv3调用SDPA，实际后端可避免保存完整矩阵，故此数只是最坏的显式物化量，不是本次测得用量。上游block逐层运行且本方案未加入activation checkpointing；冻结block权重仍不能切断IR patch梯度所需的autograd图。是否走融合SDPA、实际保留哪些张量，必须在目标GPU/AMP下测量。

8GB显存仍 **未准入**。R38-C3母体在天选RTX 5050的Final100训练峰值reserved约6018MiB；压力阶段最低可用显存约760MiB。[R38实测](MMD_R38_gpu_execution.md)证明原配方已用掉大部分余量。RPSB要保存IR trunk反向所需激活；冻结权重不能用 `no_grad` 消除这些激活。新增参数不到1M并不能代表显存安全。此次CPU小图结果无论通过与否，都不能替代真实GPU上的b2显存峰值准入。未经单独GPU准入，不将该方案声明为可在8GB上运行。

## 预训练来源、许可与比赛资格

DEIMv2母体的最初公开初始化来自官方 DEIMv2-X COCO checkpoint（R28固定recipe记载SHA256 `c15e1860118e6841f8f803219507dbfb630c2aa0164ab723c339b94e554bae7f`），其DINOv3-S+预训练权重来自LVD-1689M谱系。当前R38 checkpoint又在MMD Train1400上继续训练；本轮不获取新权重、不下载数据。DEIMv2固定源码和权重许可是其自有 **非商业许可**，并明确第三方材料由各自条款控制；不能简称Apache-2.0。[DEIMv2官方固定版本许可](https://github.com/Intellindust-AI-Lab/DEIMv2/blob/f005f50ce565e63f6c298feccb51901a98c3d035/LICENSE.md)。

DEIMv2中DINOv3的代码和权重适用Meta的单独DINOv3 License。其不是标准Apache/MIT许可；再分发材料或衍生材料需附该许可，研究发表需致谢DINOv3。[DINOv3官方许可](https://github.com/facebookresearch/dinov3/blob/ffb4bb89c6558ca3244655c25a3955d01788b732/LICENSE.md)、[DINOv3官方架构实现](https://github.com/facebookresearch/dinov3/blob/main/dinov3/models/vision_transformer.py)，以及 [DEIMv2固定版本适配器](https://github.com/Intellindust-AI-Lab/DEIMv2/blob/f005f50ce565e63f6c298feccb51901a98c3d035/engine/backbone/dinov3_adapter.py)。

现有竞赛规则明确只使用官方训练集/统一测试集并禁止扩充外部数据，但现有资料没有明确裁决公开预训练权重及其上游COCO/LVD训练数据是否属于允许的初始化。[本地规则整理](COMPETITION_REQUIREMENTS.md)已把这一项列为未确认。因此，DEIMv2/DINOv3许可允许的非商业教育/研究用途，不能自动推出本比赛资格；需向组委会确认预训练权重和上游数据谱系是否合规。CPU架构准入不作资格背书。

## CPU准入状态与边界

天选结果由统一R47 user-systemd CPU队列执行，attempt04入口：

```bash
python -B research/rpsb/preflight.py --root /home/luqie/projects/mmd \
  --output /home/luqie/projects/mmd/runs/ops/r47-prep-04/rpsb/results
```

运行产物预期位于 `runs/ops/r47-prep-04/rpsb/results/`：`preflight.json`、source archive抽取与独立兼容补丁回执、eager evaluator import兼容回执，以及systemd单独stdout/stderr和退出码。代码先核对R38 checkpoint SHA和receipt，再从R15固定DEIMv2 archive校验SHA并仅在结果目录展开；只对这份副本应用已登记的DINOv3 torch._dynamo兼容补丁。缺失的 `faster_coco_eval` 仅通过现有pycocotools为未调用的上游eager import提供别名，不安装依赖，也不实例化evaluator。

CPU合成准入实际由天选 Linux 的 R47 `attempt04` 执行，命令与归档路径见上文。它复用已完成的前序阶段；attempt01–03 的启动/动态形状失败均保留在各自原始目录，attempt04 的准入结果为 `exit_code=0`。回执记录 CPU、CUDA 未初始化、2 个数值线程、合成输入 `128×128`，stage 用时 `10.0644 s`，峰值 RSS `1065.78 MiB`。R38-C3 Final100 EMA 的 SHA 与预登记值相符；checkpoint strict-load 后，CPU 小形状检查实例将 encoder 和 decoder 的 `eval_spatial_size` 置为 `None`，使其走动态正弦位置编码和动态 anchors。三个融合特征及检测 head 的 RGB/零残差输出完全相等；这两组 head 前向比较位于 `torch.no_grad()` 中。首个平方均值 backward 的融合 projection 梯度范数为 `6.97494`，IR patch 梯度为 `0`；第二个语义人工探针 backward 的 IR patch 梯度范数为 `0.363382`，共享 trunk 参数无梯度。bridge 共有 `907,239` 个额外参数，母体与 bridge 的 tensor SHA 均未变化。

上述回执通过的是**合成128输入下的模块接口和 autograd smoke**，并非真实训练准入：没有真实样本/标签、真实数据变换或 `DEIMCriterion`，没有对检测 loss 执行 backward，没有 optimizer 状态或参数 update，因此不构成“第二步 IR patch 已获得真实检测梯度”的证据。也没有检查正式1024配置的真实梯度、吞吐或 CUDA 显存。继续做真实训练准入时，必须使用真实样本和正式1024管线，让 RPSB 输出经过训练态母体 encoder/decoder，并把输出交给配置中的 `DEIMCriterion(outputs, targets, epoch=...)`；连续完成至少两次 optimizer update。记录首步和第二步关键参数组梯度、有限性、参数变化、Adam 状态、loss、吞吐和峰值 allocated/reserved。零 projection 初始化会屏蔽首步到 IR patch 的梯度；应观察 projection 更新后第二步是否出现有效梯度，不应把首步强制设为非零。

此前完成的本地静态检查：`python3 -m py_compile research/rpsb/model.py research/rpsb/preflight.py` 成功；`git diff --check` 成功。它们只检查Python语法和文本空白。

本任务不读Test1000、不用真实图像或标签、不开始训练、不调用CUDA、不执行optimizer update；不评分，也不测真实1024显存。即使128×128合成CPU前后向全部通过，仍只证明当前母体接口下共享冻结trunk、patch梯度及零残差路径可运行。实际数据预处理、IR有效区分布、真实样本梯度、GPU吞吐/显存、完整提交资格与最终融合价值仍未由该准入回答。

## 真实检测准入入口（已准备，尚未运行）

为补齐真实训练证据，新增独立入口 [`research/rpsb_detect_admission.py`](../research/rpsb_detect_admission.py)。它不改生产模型或冻结配置，使用 R38-C3 Final100 EMA 与其固定 1024 有效配置，从配置绑定的 Train1400 RGB/IR 配对路径读取两张有标注训练图，套用配置中的 1024 验证预处理以避免随机增强干扰。桥接接在实际 `DEIM.forward` 的同一模块顺序 `backbone → encoder → decoder(targets)` 中；检测器保持 train 模式，真实 targets 传入 decoder 的 denoising 路径，配置内的 `DEIMCriterion` 对真实输出执行反传。

该准入使用 C3 配置里的 AdamW 参数组。DINOv3 共享 trunk 按 RPSB 设计冻结；其余母体参数沿用原配置可训练状态。复制的 IR patch embedding 使用原配置中 DINOv3 patch embedding 对应的低学习率/weight-decay 规则，其余新增 bridge 参数使用原配置全局 AdamW 学习率与衰减。入口要求每个 trainable 参数恰好进入一个 optimizer group，并记录实际梯度、有限性、参数变化、Adam 状态和 RPSB关键子模块。首个真实检测 update 要求零初始化 projection 获得梯度，并允许 IR patch 梯度为零；projection 更新后，第二个真实检测 update 要求 IR patch 获得有限非零梯度。若 AMP 跳步或梯度不符，入口失败退出，不把 attempt 计作 optimizer update。

仅在 R45 正式训练释放 GPU、GPU 利用率低于5%、已用显存不高于1GiB时运行。入口遇到仍在执行的 R45 large 训练进程或 GPU 资源不空闲会在初始化模型前失败。准备好的命令如下；运行前先检查 R45 已退出训练并确认正式评分没有待执行：

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
  /home/luqie/projects/mmd/.r45-envs/ltdetr/bin/python -B research/rpsb_detect_admission.py \
  --root /home/luqie/projects/mmd \
  --output /home/luqie/projects/mmd/runs/ops/rpsb-real1024-two-update-01
```

天选上的只读数据路径审计已完成，机器回执为 [rpsb_data_audit_20261207.json](evidence/rpsb_data_audit_20261207.json)：原配置中的 Windows 路径已按 `projects/mmd` 后缀映射到当前 Linux checkout；visible、infrared 和 COCO train annotation 均存在；annotation 是 1,400 张、12 类（ID 0–11），与 H600 manifest 的文件名交集为0；两张有标注样本的 RGB/IR 文件都可读。该配置的验证变换是直接 Resize 到1024、ConvertPILImage、Normalize，入口会去掉共同预处理里的 Normalize，再按真实模型契约分别归一化 RGB 和 IR。此项只读取配置、COCO JSON、split manifest 与两对文件元数据，没有构造 detector、调用 CUDA 或执行 loss。

截至本报告，真实训练入口只完成代码准备、静态语法检查和只读数据路径审计，尚未调用 CUDA、构造真实训练计算图或 optimizer，也未执行更新。它仅读取 H600 文件名 manifest 做零重叠校验，不读取 H600 图像/标注，也不打开 Test1000 内容。因此真实检测 loss 两步、GPU峰值显存、吞吐以及8GiB适配仍为**资源待释放、未验证**；该入口不是正式长训授权或收益证据。

代码SHA256（本地静态版本，systemd交付回执另核）：

| 文件 | SHA256 |
|---|---|
| `research/rpsb/model.py` | `7fee979c6a125c6263b72683d3d210d13a23816c5db46ef38edf63d533310bb8` |
| `research/rpsb/preflight.py` | `7fc022030d5a9859efbba560852aca41e56355d1dbfde567f066261cb1c5ffc6` |

## 真实检测两次更新准入结果(2026-12-07,R45 结束后)

入口 `research/rpsb_detect_admission.py`,启动脚本 `research/rpsb/launch_real_admission.sh`,天选 RTX 5050,R38-C3 Final100 EMA 母体,Train1400 的两张有标注真实 RGB/IR 图(1024²),配置内 `DEIMCriterion` 与 AMP/GradScaler,AdamW 参数组沿用 C3 配置。不保存 checkpoint,不读 H600 图像/标注,不碰 Test1000。

**attempt05 通过,退出码 0**(`evidence/spatial_rgbir_20261207/rpsb-real-two-update-attempt05-receipt.json`)。
- 第 1 次真实 update:零初始化 projection 的 6 个张量获得非零梯度,IR patch 梯度为 0(零初始化下预期),共享 DINOv3 trunk 无梯度。
- 第 2 次真实 update:IR patch 的 2 个张量获得非零梯度(参数最大变化 3.7e-6),共享 trunk 仍无梯度。
- 总 loss 约 28.7 和 29.9(attempt04 因目标框是绝对 xyxy 像素而约 1.5e5,已判无效)。
- 峰值显存已分配 2783 MiB、保留 2910 MiB;峰值 RSS 2924 MiB;总用时约 7 秒;可训练参数 23,281,761,冻结 DINOv3 trunk 28,697,472。
- GradScaler 前 6 次尝试因初始 scale 65536 溢出而跳步(65536→1024),均写入回执;第 7、8 次尝试完成两次真实 update。

前序尝试保留在天选 `runs/ops/rpsb-real1024-two-update-20261207/`:attempt01(启动脚本缺 PYTHONPATH)、attempt02(上游 `Compose` 读 `policy['epoch']`)、attempt03(把 AMP 溢出当致命错误)均为工程故障,退出 1;attempt04 退出 0 但无效(缺 `ConvertBoxes`),附 `invalid_note.txt`,不可引用。

**边界**:这只是工程准入。batch 为 1(两张图依次),不是正式 b2,所以 b2 显存峰值与吞吐未验证;两次 update 不能说明收益,未评分任何检测结果;预训练权重的比赛资格仍未向组委会确认。
