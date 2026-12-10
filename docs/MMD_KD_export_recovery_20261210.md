# KD 配对导出故障恢复（2026-12-10）

**普通臂训练已完成，复用 Final EMA；恢复链由独立 systemd 服务持有。未重新训练普通臂，未重复 CPU/GPU 准入。** 本报告仅交付修复与恢复部署，不等待 KD 训练结束，不据启动成功宣称评分通过。

## 故障与最小修复

原服务 `mmd-kd-paired-ca0979d` 在普通臂完成 3 轮后，进入同进程导出时失败，退出 1：`ValueError: faster_coco_eval.__spec__ is None`。

实际链路为 `heterogeneous_kd.train.run → post_export.export_and_score → rpsb_post_export.main → rpsb_train.build_data → preflight.install_unused_evaluator_alias`。训练已调用过 `build_data` 并在 `sys.modules` 中安装了无 `__spec__` 的 `faster_coco_eval` shim；导出再次调用安装函数，`importlib.util.find_spec` 对现有无 spec 模块抛错。独立 4 图导出进程曾通过，因此先前未覆盖同进程重复安装条件。

修复只改变实际导出的进程边界：普通臂直接独立 export-only；KD 原训练入口加 `--skip-export`，保存 Final 后再以独立 export-only 进程导出。两个进程各只调用一次原生数据构建路径，避免重复 shim 探测。**未修改 shim 全局实现、训练源文件、模型/损失/优化器/EMA/数据配置、评分器或依赖环境**，也不安装依赖。

这样保留两臂相同的原始训练源码身份和全部冻结配置；没有为了导出修复改写普通臂历史身份来迎合 KD 配对门。

## 普通臂 checkpoint 实测核验

[实际核验回执](evidence/heterogeneous_kd_20261210/export_recovery_550af6d/checkpoint.json)：

- 原目录：`/home/luqie/projects/mmd/runs/ops/heterogeneous-kd-20261210/paired-3ep-ca0979d-20261210a/ordinary`。
- `final-ema.pth` SHA256：`878977a8ea32210a7f51b52318e6e670dc19b4ffb4ecf6e17577431a3b9f534c`，与 `complete.json.final_ema_sha256` 一致。
- checkpoint 完整可读取；其实验 identity 与 complete 一致；EMA 参数/缓冲摘要与 `epoch-03.json.ema_digest` 一致。
- `epochs=3`、`last_epoch=2`、`global_update=2100`、`ema.updates=2100`。
- 原 complete SHA256：`447f69c1b7f9c6f97c3c5dbdd84ccfb5250fb4b4282b04d16c0d144652a9210a`。其中训练完成与 H600 未完成是两个独立事实。
- 核验仅 CPU 读取和身份比较，未初始化 CUDA，未重跑准入。

## 恢复部署

恢复脚本提交 `550af6df6d47efbc56602e0404cc7843844cc28a`，脚本 SHA256 `d108089e0101c199db4678d86aed5a9fcda044331e0bb06a614e3a34964132dd`。

- 服务：`mmd-kd-export-recovery-550af6d.service`。
- 训练/导出实际源码仍为已核验部署 `/home/luqie/projects/mmd/runs/ops/heterogeneous-kd-20261210/deploy-formal-ca0979d`，提交 `ca0979de64fbc0b99cc4e6d049d4bc228dbf68c3`；启动前逐文件 SHA 校验。
- Python：`/home/luqie/projects/mmd/.r45-envs/ltdetr/bin/python`。
- 新输出：`/home/luqie/projects/mmd/runs/ops/heterogeneous-kd-20261210/paired-export-recovery-ca0979d-20261210a`。
- 新 ordinary 目录只链接原 Final EMA，并复制原 complete 作为独立恢复视图；导出只更新新视图。原失败日志、退出码、未完成导出目录、complete 和 checkpoint 全部保留，不覆盖。

严格串行：

1. 普通臂已有 Final EMA → 完整 600 图导出及冻结评分。
2. 普通臂两套完整固定池评价。
3. 原冻结 KD 3 轮 / 2100 更新，读取上述普通臂恢复视图与固定池回执；使用已有缓存和已通过覆盖回执。
4. KD Final EMA → 独立进程完整 600 图导出及评分。
5. KD 两套完整固定池评价。

任何阶段非零即停止后续阶段，保留独立 stdout、stderr、退出码和起止时间；不自动重试或重训。共享 GPU 锁由实际 GPU 工作持有。systemd MemoryMax=6GiB、MemorySwapMax=0、RuntimeMax=7200秒；每次导出评分硬超时600秒、固定池900秒、KD训练3900秒，KD原有训练wall/GPU及资源停线保持原值。

[实际部署回执](evidence/heterogeneous_kd_20261210/export_recovery_550af6d/launch.json) · [实际执行脚本](evidence/heterogeneous_kd_20261210/export_recovery_550af6d/launcher.sh) · [源脚本](../research/heterogeneous_kd/recover_paired_export.sh)

部署交付后停止轮询，不等待训练或评分完成。后续只读监控：

```bash
ssh tx 'B=/home/luqie/projects/mmd/runs/ops/heterogeneous-kd-20261210/paired-export-recovery-ca0979d-20261210a; cat "$B/stage.txt"; tail -n 2 "$B"/*.stdout.log; test ! -f "$B/exit_code.txt" || cat "$B/exit_code.txt"'
```

不要再次运行恢复脚本；已有输出目录会拒绝覆盖。下次会话读取当前阶段、实际退出码、complete 和实际评分产物，不重复训练。
