# 断网交接：KD CPU 工程收口

远端分支：`origin/research/heterogeneous-kd-20261209`。教师决策`e211a30`，配对合同/固定池入口`44400e3`，完整阶段实现`926a017`；最终文档与离线脚本修订见本文件所在最新提交。

天选base `/home/luqie/projects/mmd/runs/ops/heterogeneous-kd-20261210`。部署目录 `deploy-final`，其`SOURCE_COMMIT`记录执行源码提交，`SHA256SUMS`逐文件核验。数据/旧模型仍在原项目目录，未改脏主树或旧部署。

服务 `mmd-kd-offline-cpu-20261210.service`，systemd user service、MemoryMax6GiB、Swap0、RuntimeMax900秒、CPU单线程、CUDA_VISIBLE_DEVICES空。启动后不依赖SSH/Mac/Codex。输出 `offline-cpu-final`：`stage.txt`、每阶段stdout/stderr/exit_code、总`exit_code.txt`，成功才生成`complete.txt`。任一阶段失败即停，不能据进程启动推断准入通过。意外OOM/超时另查systemd Result/ExecMainStatus。

仅CPU队列：新增response负控→缓存存储/身份/续接合同→真实正式入口普通臂两图一更新后保存→轮边界恢复到第二个一更新epoch→C4/ECDet各一图原生缓存生成器。未运行正式KD、GPU准入、全Train1400缓存或H600新模型评分。生成器尚未完成必要验证，用户的条件GPU缓存授权尚未满足；不得让CPU链自动启动GPU。

已修代码：cache Reader/manifest接口、分片教师资产绑定/重复拒绝、类别argmax一致性、模型/EMA/optimizer/checkpoint身份及原子Last、首轮覆盖失败禁止resume绕过、FP32损失与更新前finite、源码归档/活动教师树核验、Final独立重导出。当前实际未准入：CPU最终部署链、真实KD完整缓存/coverage、GPU BF16新正式路径、4图adapter与全600评分。昨日attempt07失败回执保持不变。P1延期。

监控：
```bash
ssh tx 'systemctl --user show mmd-kd-offline-cpu-20261210 -p ActiveState -p SubState -p MainPID -p ExecMainStatus -p Result'
ssh tx 'cat /home/luqie/projects/mmd/runs/ops/heterogeneous-kd-20261210/offline-cpu-final/stage.txt; cat /home/luqie/projects/mmd/runs/ops/heterogeneous-kd-20261210/offline-cpu-final/exit_code.txt 2>/dev/null'
ssh tx 'ls /home/luqie/projects/mmd/runs/ops/heterogeneous-kd-20261210/offline-cpu-final/*.exit_code.txt; tail -20 /home/luqie/projects/mmd/runs/ops/heterogeneous-kd-20261210/offline-cpu-final/*.stderr.log'
```

下一会话：先读本文件、`MMD_KD_teacher_decision_20261210.md`、`MMD_heterogeneous_KD_execution_20261210.md`和离线首个失败阶段回执；只修该阶段，新输出目录继续，已通过检查不重跑。package-a/b保留打包遗漏/常量引用失败现场，已修。若CPU生成器最终通过，再核对用户条件授权、当前资源与实际源码身份，另起完整C4→ECDet→CPU audit串行任务；本轮未挂GPU任务。
