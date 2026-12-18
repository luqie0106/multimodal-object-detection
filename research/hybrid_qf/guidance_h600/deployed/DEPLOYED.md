# B2 无训练同源 reserve：全 H600 评估已入持久队列

正式授权 Sentinel_395f146efc9881919b696e323f60c415，回复原审批卡 Sentinel_5b4d6e8ea6fc81919c2f7b23c248610d。**真实读回 #125 queued，排在 #124 Hybrid-QF A D/R 开发补导后，#115 高分辨率生产仍在运行；没有抢占、没有重排、队列未暂停。** 未开始 GPU、无 AP 结论。

原研究协议 fd289c6 不变。CPU 预备完成并已封存原 H371 的 NATIVE/GUIDANCE、全 H600 Dense native 参照、现有 E/R 缺失229图候选及帧/场景身份元数据。新增 CPU 实耗4.473核秒、墙4.519秒，累计准备同时计入已实测只读核查8.040核秒、4.215墙秒。此处分先绑定旧原生输入；真 GPU 仍需先校验 D_A 旧 witness，以及新229的 Dense NATIVE 逐行等于已有600原生对照，否则止并写回执。没有使用学习权重、拟合或 H600 选参、没有 Test1000、没有提交。

持久 systemd 实际资源限：GPU 持锁360秒，CPU 840核秒、墙1500秒、RAM6 GiB、CUDA reserved4 GiB、磁盘0.35 GiB、无 swap；标准现有 GPU 锁与 CPU 重评分锁，不新增 worker。新推理只在缺失229图产生 D_A 与 NATIVE/GUIDANCE 正式候选（少数旧 D_A 对齐图只用于身份准入并计入预算）；封存完整600图后进入固定成熟池评分。两池各600图逐行精确重放真实 REF，保持 C3/IRX/RF 等旧来源和原真实折外信用。只比较 REF／Dense native×2／Dense GUIDANCE×2，不额外赋予 reserve 票；S0 无 SAM、Agree20、HS。GPU完全退出后先归还锁，原队列仍等待本服务 CPU 尾段；未改变调度方式。

执行规格 SHA256 fce105ce2b09e3370b782287d0edcff9660217f119b372ba93f1379d3c6c3740；运行清单 cec90ee0cbe7f059222798a325a2727960bf1ba80c0989ad35342d540bcd9aa3。这里只发布代码、栈内哈希和紧凑回执，不发布预测、模型或帧身份。正式终态另报。