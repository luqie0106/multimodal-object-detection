# G 零更新否决探针｜执行锁定

只执行[原方案 24f5417 §0、§3](https://github.com/luqie0106/multimodal-object-detection/blob/24f54176b443f80ad46859d017946436760762eb/research/native_information_r2/PROTOCOL.md)已获批的 20 个 b2 批次。锁定 A700 清单固定顺序前 40 图、原训练去强增强窗口（epoch marker 48）、原生 train loader、原弱翻转、FP32 criterion + BF16 前向。保留 DN、pre、FGL、DDF、LQE、Hungarian、GO 和损失权。仅用 A700 与 C-3R A700 F₀ Final50 EMA，核系列原始文件与真实源哈希。无 H600、B700、Test1000、正式评估、任务推理或训练更新。模型参数完全冻结、BN 使用原统计，保留原生 train 分支。没有构造优化器或可更新 EMA，不写出权重、梯度大张量、BN 或任何 RNG 状态。

**梯度身份。** 原生 decoder 的显式 gather T 既供普通查询，也供编码器回归监督。直接读取共享 T 的梯度会把原编码器框监督误记给 G。只给普通 query content 连接同值的独立 view Tq，其余路径仍走原代码。对同一 G 前向一次 autograd 取得 ∂L/∂M 与 ∂L/∂Tq；用真实 TopK I、有效位 V 计算 g_direct = V × scatter_add(I,∂L/∂Tq)，随后 g_old=g_total−g_direct。模型的真实投影展平 memory M 作为局部叶子，保留 encoder-proposal、cross-attention value 及后续 decoder 计算图；范数分母包括全部 M 行（含无效位和未选中位）。各尺度报告范数、平方范数份额、选点/有效位、余弦；FP32 汇总不声称逆转 BF16 反传量化。不是测参数梯度，不推断 AP。

首批先执行原生 C 无梯度前向，在内存恢复相同 RNG 后执行 G，必须核对全部原生输出同值。C 不另做反传。前向不一致、非有限、旧项范数为零或预算不足，工程停。20 批均完成、median ‖g_direct‖/‖g_old‖ <.05 即 STOP；≥.05 只报另审建议，不能当提分或开训练。所有参数、BN、缓冲的无更新检查必须通过。原共享锁、3 GPU 分/6 核分/7 服务分/9 GiB/6.5 GiB reserved/.1 GiB 新盘/零 swap，含全部失败；2 worker、2 线程上限、低优先级。J、长训与 main 不受影响。
