# C-NEAR：一次导入修复及原预算内继续

负责人 `Sentinel_27fe3a365d448191950c251ff1cc9b39` 批准。保持 [原冻结](PROTOCOL.md)、[首次工程停止](RESULT.md) 和已验收中点。唯一导出修补为将 `import quality` 放到 `from engine.edgecrafter import decoder` 之前，使之与原生已验证入口一致。无算法、模型、数据、AP 或门槛变更。

不重复 assemble；以原失败回执／身份／中点 SHA 验证已完成阶段并直接继续两条导出和冻结 B700 评分。首次持锁 1.405349 秒、CPU 2.900866 核秒、墙钟 4.214926 秒、盘 50,524,160 B 计入原总预算；峰值内存及 CUDA 仍不超过原上限，服务累计不超过 8 分钟。新回执另存，不覆写旧文件，不读取 H600 或 Test1000，不做生产。

仅在 **P-hard 的本次恢复任务真实登记于原 FIFO 前序** 后，登记一次 `c-near-20261216a-import-resume`，串行执行、无抢占、长训原 HOLD 不动。新源码根目录 `runs/research/c-near-20261216a-import-resume/source`，READY 指向当前固定执行 commit，哈希覆盖 `PROTOCOL.md, IMPORT_RESUME.md, common.py, export.py, score.py, run.py, fifo.py`。除本次补丁，不追加其它修复或试验。
