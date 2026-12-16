* **“精确单图 AP 不能解释同时编辑。”** R34 把同图同类的全部修改作为一块，保留真实重配。PAIR 在十档净少 11 个命中，但按类分母归一后召回已经是 **+.05094 pp**；孤立各块的入口 AP 边际和 **+.04864**，全部一并修改 **+.05072**。跨图剩余仅 **+.00207 [−.00426,+.00536] pp**。在 70 个匹配位发生变化的块里，66 个块可由前缀支配直接排除任何跨图背景下的严格反号，实测入口对出口只有 1 个反号。此次不值得为跨图定价单独上新学习器。这不是 AP 可加定理。

## 3. 下一步决策

1. **停**：不继续优化原 ADD/JOINT 切换、扩大越界量、重做隐状态差分门、改变阈值相位、从取整负对照倒选策略，或按另一个物体的动作做全图校正。局部反例不改写既有科研裁决。
2. **保留已查明的必要区别**：固定原建议、开放全部合法席并允许不动的放松上界约 +.49320 pp；全部动作的精确带标签空间 +2.16356 pp。两者都没有证明推理时能识别这些机会。可跨应用复用的是作用域审计、签名等价与前缀支配证书、离散匹配和精度包络账本，不是带标签的动作选择器。
3. **对后续独立评估的投入条件**：只有当新增亲本或真实局部观测能提供区别于现有接口的证据，才有理由再评估“同等动作数下能否区分救回和损伤”。现有结果没有验证任何新亲本或局部视觉机制的效果。应与简单置信度及强原生对照比较，保留原位风险、宏平均和真实加入池后的边际评分；换一个同信息网络或重复 B700 不能构成独立确认。本批不启动后续任务。

## 4. 冻结、追溯与资源

[历史排重与数学起点](THEORY.md) · [六份独立服务累计账](BUDGET.md)。分支从 `f6289452a72cd1396afdca45afb356f7be72dc63` 派生，以下每项均先单独冻结、推送实现、再执行。每份报告链接到公式、具体门槛、实现代码、结构化指标、核时与大表索引。全部新文件只在 `research/r29` 至 `research/r34`。

|研究|预登记|实现|结果（固定提交）|缓存索引|
|---|---|---|---|---|
|R29-O 机会分配|[79d8903](PROTOCOL.md)|[9664e62](r29.py)|[66b09da](https://github.com/luqie0106/multimodal-object-detection/blob/66b09dabae9a71d78e453c1d5857ee15a743e003/research/r29/RESULT.md)|[资产](ASSETS.md)|
|R30-P 阈值相位|[45b2b50](../r30/PROTOCOL.md)|[05232c9](../r30/r30.py)|[9288f47](https://github.com/luqie0106/multimodal-object-detection/blob/9288f4765b538e3fbadebc213e6096ad824c656f/research/r30/RESULT.md)|[资产](../r30/ASSETS.md)|
|R31-S 越界必要性|[6c664fa](../r31/PROTOCOL.md)|[3e2f198](../r31/r31.py)|[afff188](https://github.com/luqie0106/multimodal-object-detection/blob/afff1884787c687b388999e6629d0fee59e0cdc8/research/r31/RESULT.md)|[资产](../r31/ASSETS.md)|
|R32-L 像素边界格|[ba7feda](../r32/PROTOCOL.md)|[cd8c783](../r32/r32.py)|[dc0d9d1](https://github.com/luqie0106/multimodal-object-detection/blob/dc0d9d18e8ac6e66a39b0a8c462729f54b9dcf24/research/r32/RESULT.md)|[资产](../r32/ASSETS.md)|
|R33-X 同图跨目标传递|[cb7721e](../r33/PROTOCOL.md)|[440c28d](../r33/r33.py)|[f3e43b1](https://github.com/luqie0106/multimodal-object-detection/blob/f3e43b1dc005bd382a541e6b12cb8fabcf9120a9/research/r33/RESULT.md)|[资产](../r33/ASSETS.md)|
|R34-I 跨图 AP 干涉|[758d7f1](../r34/PROTOCOL.md)|[13aac03](../r34/r34.py)|[7c88534](https://github.com/luqie0106/multimodal-object-detection/blob/7c885347a5d60aca54b6601e9dfa1eaa03c40a41/research/r34/RESULT.md)|[资产](../r34/ASSETS.md)|

六项一次退出均为 0，**225.097901 核秒（3.751632 核分）**，累计服务墙钟 242 秒（不含阅读、写代码、归档等），最大主存峰值 1.182 GiB，零 GPU、零 swap。仅 R29 做了 35 个折外小头拟合，其余零拟合。每项实际 CPU 都在各自 20 核分钟以内，合计未超过 120 核分钟。单物理核、单数值线程、nice 19、idle IO，独立 systemd 服务均已退出；训练线程与其同胞分离，未观察到 CF-MRC 资源冲突。没有读取 H600、Test1000 数据或修改生产、既有科研及 main。
