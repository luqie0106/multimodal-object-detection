# R44 开放式融合架构研究

目标是实际比赛收益。继承历史方法的正负证据，不把原来某个失败实现当成整个架构方向的否决，也不以H600严格涨分或固定候选数量当人为门槛。

本轮入口在V28–V33生产包完成、拉回Mac并签收后才允许运行。只读取H600缓存，使用Windows CPU；不修改已冻结生产配方，不访问Test预测做参数选择，不根据线上反馈反向调参。

## 当前方案

[协议](protocol.json)在本轮新结果产生前固定：

1. **FamilyCap**：保留真实WBF关联与置信度，对同家族重复来源的坐标质量贡献封顶，针对YOLO多视图及旧X/C3高相关几何。
2. **FamilyMedoid**：按家族封顶后的几何一致性选择真实成员框，保留原生严格几何；不用GT或固定偏袒C4。
3. **ExpandedContext**：融合pre200联合C4-NMS90和Best原生备选，场景OOF学习集合边际TP效用，允许候选身份和最终预算一起变化。
4. **ExpandedFamilyCredit**：同候选池增加C3/C4/Best容量受限见证及家族支持，检验新亲本信息能否帮助选出保留的原生框。
5. **ExpandedQuality**：改为绝对定位效用目标，由最终NMS处理重复竞争，区分初始顺序责任与定位质量。

附带旧头迁移到扩展池的`TransferExpanded`控制。旧基准是R43已完成的`CB-V16-C4`，无Full，以免把Full训练内质量用于拟合方向；它仍有H600历史选择和共享场景偏差。原五折场景互斥，所有新头只用相应训练折标签。没有用GT筛选进入候选池的框。

这组机制来自R43定位信息损失、R42家族冗余、R31容量受限见证及R16/R23–27候选几何/排序失败记录。没有机械搜索权重、NMS阈值或头容量。若出现具体新机制，可另写有区别的协议继续；不为穷尽方法列表而无限研究。

## 执行

```powershell
./research/r44/launch.ps1 -Attempt architecture-01
```

前置签收：`runs/ops/r43-production/mac-delivery-receipt.json`。输出：`runs/research/mmd-r44/architecture-01/evidence/`；stdout/stderr及退出码在同attempt的`logs/`。数值库单线程、BelowNormal；建池四进程，头拟合三进程；每个架构80轮HGB固定参数、无early stopping和参数扫描。全部模型/候选/NPZ保留忽略目录，源码、协议及小型汇总才进入Git。

## 接管后完成状态

- V28–V33已完成Windows最终回执及Mac签收，交付根目录`runs/delivery/r43-v28-v33/`。
- `architecture-01`五机制及迁移控制完成，原基准600/600精确重放、15个OOF头。
- `decoupled-01`复用OOF绝对质量选几何；`calibrated-01`逐源逐折110个isotonic校准器及四种Soft-NMS/voting；`hybrid-01`保留强语义锚框的校准家族投票；均已完成并保留负结果。没有数值参数扫描。
- 汇总及决定：[研究报告](../../docs/MMD_R44_open_fusion.md)。运行证据/大模型/原生池/OOF数组均留在Windows `runs/research/mmd-r44/`，小型报告在`docs/evidence/r44/`。
- 优先候选TransferExpanded，备选ExpandedContext。H600诊断分别为60.025514%和60.042256%，原基准59.801057%；不解释为线上收益。没有变更V28–V33或生成其他Test版本。

后续阶段启动入口（已有attempt禁止覆盖重跑）：

```powershell
./research/r44/continue.ps1 -Stage summarize -Attempt summary-01
./research/r44/continue.ps1 -Stage decoupled -Attempt decoupled-01
./research/r44/continue.ps1 -Stage calibrated -Attempt calibrated-01
./research/r44/continue.ps1 -Stage hybrid -Attempt hybrid-01
./research/r44/continue.ps1 -Stage receipt -Attempt receipt-01
```

`expanded.py`是无需GT/拟合/图像读取的轻量部署候选接口；正式调用者须显式供应对应源候选、总权重和冻结头。`receipt.py`只验证已保存指标/数组/模型及正式包身份，并检查部署接口输出；不重新评分或拟合。数值工作全部在Windows完成。
