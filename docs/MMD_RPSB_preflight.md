# RPSB-minimal 架构预研与 CPU 准入

状态：**静态实现完成；天选 Linux systemd CPU 准入结果待本轮总任务执行后补入。** 当前文档不把合成小图前向等同真实数据训练准入，也不把 RPSB 定为下一轮正式主线。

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

梯度准入使用两次不改参数值的backward。第一遍在真实零投影下运行完整bridge和检测head loss，要求output projection收到梯度；此时IR patch embedding梯度为0是零残差初始化的预期首步屏蔽。第二遍对IR语义图及三个语义projection输出乘固定非均匀探针张量构造loss，要求梯度穿过共享冻结DINO block到独立patch embedding，同时trunk全部参数保持无梯度。之后核对bridge参数和母体全部tensor前后hash相等。探针不创建optimizer，不执行 `step`，不使用`.data`或参数赋值；这证明IR patch的autograd路径能工作，也区分“首步被零投影屏蔽”和“冻结trunk+no_grad导致永久断梯度”。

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

CPU准入结果：**待attempt04执行并回填。** attempt01在R47总队列构建元数据时因未定义的 `model` 引用失败；attempt02在RPSB阶段前停止。attempt03已加载母体并执行到64×64合成检测head比较，但上游encoder用母体1024缓存位置嵌入时与小输入token数不匹配（`with_pos_embed`尺寸错误），因此没有完成RPSB准入。修复是在母体strict-load后仅对该CPU小尺寸检查实例将encoder与decoder的 `eval_spatial_size` 设为 `None`，使用DEIMv2上游支持的动态位置/anchor路径；模型和checkpoint tensor保持不变。probe尺寸改为128×128，stride8/16/32共336个anchor位置，足以保留母体的300-query输出。attempt04复用已成功的R47阶段并重跑准入；不单独启动或监视该阶段。原始结果证据、退出码、R45运行快照及resource telemetry由R47总任务统一归档；不会在本机Mac运行模型。

此前完成的本地静态检查：`python3 -m py_compile research/rpsb/model.py research/rpsb/preflight.py` 成功；`git diff --check` 成功。它们只检查Python语法和文本空白。

本任务不读Test1000、不用真实图像或标签、不开始训练、不调用CUDA、不执行optimizer update；不评分，也不测真实1024显存。即使128×128合成CPU前后向全部通过，仍只证明当前母体接口下共享冻结trunk、patch梯度及零残差路径可运行。实际数据预处理、IR有效区分布、真实样本梯度、GPU吞吐/显存、完整提交资格与最终融合价值仍未由该准入回答。

代码SHA256（本地静态版本，systemd交付回执另核）：

| 文件 | SHA256 |
|---|---|
| `research/rpsb/model.py` | `7fee979c6a125c6263b72683d3d210d13a23816c5db46ef38edf63d533310bb8` |
| `research/rpsb/preflight.py` | `7fc022030d5a9859efbba560852aca41e56355d1dbfde567f066261cb1c5ffc6` |
