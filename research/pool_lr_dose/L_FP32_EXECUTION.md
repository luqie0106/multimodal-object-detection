# L E6 精度传递：一次诊断执行入口

授权 Sentinel_c37b5f04d5788191b45f0467196b8ee3；仅按 [冻结原方案](L_FP32_TRANSFER.md) 进行两池 native/FULL 的匹配和 WBF/排序/容量血缘。没有新 AP 处理臂或训练，现阶段施工与本机合成夹具，没有运行 H600 正式分析。

真实旧源读验：同一 L precision bank 1c5ef9c…；独立 score fe764b5b…；LB完整 ca2b9b4e…；两个不含 L 但固定含 B 的旧 B-only 参考 JSON 在原四臂 ledger，各由旧完整收据内的 prediction_sha256 绑定。Mac 没有这一 exact bank/P2/P13 sealed core，不宣称可离线替代；未从天选搬大文件。

新 [guarded_transfer.py](guarded_transfer.py) 由 sole operator 用原 CPU sidecar守护与重放锁启动，仅随实际隔离资源通过，无新的调度或等待 reservation 耦合。单核6/单数值线程、CUDA不可见、Nice19/IdleIO、MemoryMax4GiB、MemorySwapMax0、RuntimeMaxSec1500、LimitCPU不超过1080、独立工作目录、不自动重试。已在GPU活动或优先切换时退出留待。正式 ready 必须绑定 source四文件与用户原协议硬限；早于真实 guard 不创建运行 permit。该次失败不能动旧正式结果或阻塞训练。

[replay_transfer.py](replay_transfer.py) 使用原 source/score.py 的同一规范化原生入口、原历史B/L/双池真域，以及原 core.trace/RealCredit/NMS/submit；第一批32张两池两臂128个S0严格比对，全部通过/预算内才核旧GT并且将每对区分为已覆盖、ID新增/丢失、L70、WBF聚类与固定成员衰减、pre200/旁路、真实信用排序、去重和席位竞争。正式一对一配对只复读并核等历史 .50/.75/.90/.95 的 native/rescue/damage，不是新AP。原 REF OUTPUT 始终逐项精确比对，真实参考框数据全程不变。GT仅下游科研，不进入任何融合或部署输入。

失败时只保存已完成的无标签 gate 或部分稀疏账本，不解释为机制阴性，不自动追加一臂。任何实际入流/成员对应错误、重放超限、候选记录有误、或原FIFO切入更高优先任务，立即停。合成验证仅针对身份/破同分/正式旧配对计数门。
