# Hybrid-QF B2：同源编码器候选与原生 FDR 辅助支路

**状态：真实 Dev 一步 CPU 准入通过；待单独批准 GPU 正式验证。** 未执行正式训练、H600 评价或拟合，未访问 Test1000、未修改队列、未启动 C，无生产变化。

## 修的不是残差大小

- 原生检测器完全独立运行，先完成原生输出，再调用同一个冻结 decoder 的辅助轨。原始 WBF 和原生输出不被替换，也不人为锁住最终 Top100 席位。
- WBF 与各原始族候选只引导 encoder **选索引**。从真正 native Top300 之外的检测器 reserve 中选配对，token 由该索引的 masked memory 原样取出，reference 用该 token 的原生 enc_bbox_head + 同索引 anchor。不会拿 WBF 坐标配中心采样特征；每张图也先复算原生 Top300 对并逐张验证内容和 reference 身份。
- 用冻结真实 ECDet decoder 的最终 33 档四边 FDR 输出作起点，训练一个分布-logits 残差，原生 `Integral`、非均匀 bin 权重与 `distance2bbox` 坐标变换不变。GT 使用原 `ECCriterion.loss_local` FGL 插值两邻 bin、按当次框 IoU 权重，配 L1/GIoU；系数沿用母体 0.15/5/2。未人为加入没有教师语义的 DDF。
- 定位正例为真实官方 B700 GT 与相同类别辅助框的一对一可行分配，初始化先验 IoU 至少 .40，避免远处强制匹配。类别来自冻结 auxiliary 的同类原生分类，不再学习重建完整候选排名。独立 usefulness head 在匹配修正框越过原生最终输出未达到的 .50/.75/.90/.95 阶档时为正，区别“原生漏检补充”与“提高既有真阳性定位”。它只为新增视图排序或竞争；不是原生删框标签。此训练目标是部署收益代理，不等于 AP 或净新增 TP。

## 一次真实 CPU 准入

- 主机天选，CPU-only、CUDA invisible、nice 19、限制 0.65 core、3 GiB/no swap，使用 B700 官方训练标注及已存在的 E/R/D B 候选缓存。从按 GT 数量固定排序的开发帧做第一个可行正路径（本次第一帧成功）。这只是工程准入，不作抽样收益主张。
- 96/96 额外同源 query 来自真实 guide 指定的 reserve（排除 native Top300），44 个 GT 中 33 个形成可行一对一定位对。6 个严格定位改善目标、0 个漏检补充目标；严格定位正例路径已验证，不用这一个样本宣称建立了实际召回收益。
- 开关辅助后的 native tensor 和 100 行原生结果逐项相等；FDR 残差零初始化时，辅助 seed 坐标最大可容忍差 1e−6。源回执字段 `zero_fdr_seed_exact` 指该 1e−6 合同，原生另有精确合同。
- FGL 7.496460、单独求导的 FGL 梯度范数 0.895770，排除仅 L1/GIoU 发梯度的伪验证；整式裁剪后实际 FDR head 梯度 0.162219、usefulness head 0.185105，两个头皆完成参数更新，原生模型参数无梯度。进程 0，service 墙 29.608 s、CPU 18.893 s、峰值约 1.3 GiB，swap 0 / GPU 0。详见 `stage_b2_smoke.json`。

## 申请一次固定验证，尚未启动

- Train：复用原 Stage B 合法 NRF B700 243 图，两遍共 **486 次有效更新**，单图批次、母体和 decoder 全冻、AdamW 3e−4 / 1e−4 weight decay / clip 1，BF16 CUDA 前向、FP32 FDR 与监督，唯一权重取第 486 步。没有任何 H600 反馈进训练。首 20 步计入预算，实际吞吐、FDR梯度、显存不合格就停，不延长、不增加实验臂、不丢弃已有任务。
- 评估：只使用与旧 B 相同的 371 张场景隔离 H600 评价、原评分器。四个对照：NATIVE（走老支路）；GUIDANCE（Native + 冻结原同源 reserve）；GEOMETRY（Native + 用训练后 FDR 的坐标，辅助类别和 native auxiliary 分类分不变）；JOINT（Native + 同训练坐标和固定有用性分）。JOINT 评分为原生类别概率 × 新增条件有效性，既不改原生分也不改变候选类；四臂复用同一帧 decode、固定 .001/NMS70/Top100。评价入口语法已检查，未实跑乃至读取 H600。整体 AP 用于判断，严格阈值和召回作为机制证据。
- 估计 GPU 4–8 分钟。硬上限建议 **GPU 15 分钟、CPU 12 核分钟、墙 20 分钟、4 GiB reserved / 6 GiB 主存 / swap 0**，约 250 MiB 内新增磁盘。依据旧 B 同型号 RTX 5050 的 486 步 + 371 图真实锁耗 154 秒、当前额外运行真实 decoder 以及输出 scorer，非本分支 CUDA 实测。后续使用既有 systemd + GPU lock；不抢占正在排队的既有任务。只有两项真正的联合候选比较有实际增益才讨论成熟池；本次不含生产/C。

执行入口（仅在授权后由持久化封套调用，先锁 GPU 并提供正确 FD）：

```bash
PY="$PWD/.r45-envs/ltdetr/bin/python"
CUDA_VISIBLE_DEVICES=0 "$PY" -Bu "$J/src/stage_b2.py" train --device cuda --steps 486 --out "$J/formal"
CUDA_VISIBLE_DEVICES=0 "$PY" -Bu "$J/src/eval_b2.py" export "$J/formal/head.pt" "$J/predictions.json.gz" --device cuda
# 先释放 GPU lock。
CUDA_VISIBLE_DEVICES= "$PY" -Bu "$J/src/eval_b2.py" score "$J/predictions.json.gz" "$J/report.json"
```

实际 CPU 路径为 `runs/research/hybrid-qf-b2-20261218a/src/stage_b2.py` 和 `smoke-a/receipt.json`；母体数据加载来自原 QF `c958031` 固定部署，B 的真实权重与缓存未覆盖。只发布源码和紧凑 receipts。


## 后续批准与执行封套

负责人随后批准按上述预算执行 Cascade 和 B2。这里的 B2 已在天选部署同一源码，并封存 `stage_b2_spec.json` / `stage_b2_formal_seal.json`；该步骤本身不代表训练已开始。额外保守计入此前 CPU smoke 的 18.893 核秒、29.608 墙秒及 0 GPU，使整个任务仍受 GPU 900 秒、CPU 720 核秒、墙 1,200 秒保护。持久化一过性 user systemd 管理服务，仅训练/导出持原共享 GPU 锁，评分前归还；不改现有 FIFO worker。通过计入预算的前 20 次更新实测吞吐，预计不能在硬限内完成即停，不另发未经许可的重试。

实际注册回执：`stage_b2_queued.json`。锁内在 CAS-R 后、既有 Dense 前插入，既有任务相对顺序不变。注册读回为 #112 HPR 正在运行 → #113 CAS-R queued → #114 B2 queued → #115 Dense queued，队列未暂停。不将排队报告为已启动/已出分。
