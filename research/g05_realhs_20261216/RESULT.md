# G05 单次比赛生产｜完成回执

- 冻结：[Kiro 1441253 完整协议](https://github.com/LouisLu010/multimodal-object-detection/blob/1441253da3abc4a8ed2e421cefb424566b64f489/research/kiro/reports/20261216-round26b-global-wbf-static-challenge.md)、[实施 959e7fc](https://github.com/luqie0106/multimodal-object-detection/tree/959e7fc1f2c19b3ff03061eade65ed1f86141758/research/g05_realhs_20261216/source)。保持 26 流、源与顺序、族内比例、总量 46.5，C4/Best 两旁路均固定 4/46.5。一次生产，零检测器前向、零训练、零标签、无 H600、无 Test1000 科研读取。未生成第二候选或调整任何参数。
- 原 61.7% Train1400 IRX Real + HS `4c40c712…473a` 保留：S0 1,000/1,000 精确回放，原 Agree20、HS 逐图 TXT 字节等同。仅此后对 G05 首次重放 WBF、冻结 RealCredit、NMS90/Top100；以同身份同提示查原缓存，变化提示走原 SAM33/Agree20/HS。
- SAM 2.1 复用 17,173 行，补 82,766 个唯一提示（对应 82,821 行）。G05 S0 99,994 行，其中 16,967 行有同类别、同坐标对应。最终 1,000 图与原包均不同，同类别、坐标 20,420 行，全部 6 字段相同 6,428 行。此为生产差异核验，非 AP 或线上证据。
- 唯一 `results.zip`：SHA256 `c4af48fb3d09859d43c62e7bafc08d830f27231c1a699cfddfc4422689627b11`，1,000 TXT，100,000 框，类别 0–11、每图最多 100、CRC 通过。只归档 [结构化回执](evidence/production-receipt.json) 和 [附件清单](evidence/submission_manifest.json)，不把预测上传 Git。
- 原 FIFO 持久接管；`mmd-g05-realhs-20261216a.service` 退出 0，GPU 锁已释放。CPU 777.725 核秒，GPU 持锁 366.886 秒，服务 788.310 秒，峰值主存约 5.80 GiB、CUDA reserved 3.65 GiB，新增约 14.46 MiB。无影响原长训等待设置。工程执行者未提交比赛平台；后续平台仅限单次授权，由协调者独立核验。
- 科研侧全池联合权重优化仍 BLOCKED。G05 不改历史科研裁决，不据结果继续探索或换配方。

