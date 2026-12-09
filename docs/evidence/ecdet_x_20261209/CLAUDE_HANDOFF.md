# Claude 接管：只完成当前导出与交付

用户最新边界：仅修复当前导出入口的 engine 导入，复用已通过恢复准入的 checkpoint，禁止重跑训练。完成导出、统一评分后立即更新报告并推送 main，停止新增研究。正式长训仍待用户统一授权。

## 已完成，禁止重做

- 研究工作树 `/private/tmp/mmd-next-20261209`，分支 `research/heterogeneous-kd-20261209`；文档 main 工作树 `/private/tmp/mmd-next-main-20261209`。原 `/Users/hualaiwu/Documents/mmd` 是用户 dirty tree，禁止清理、reset 或覆盖。
- 远端 TX `/home/luqie/projects/mmd`，SSH alias `tx`；不得使用队友服务器。网络偶发超时，单次短超时，不重复启动已有任务。
- 官方权重已完整到 TX、Mac、WAP，200357826B，SHA256 `be9c77cd4def8aadd0cc679944ba57412f363de2d44f7c6b900289e61316314c`。不再下载。
- CPU04严格加载通过：775状态项、762非头tensor、49818446非头参数全部载入；11新头18748参数；6组optimizer exact-once。详情 `cpu_load_summary.json`。
- 共享Loss v2：`source-guarded-04/ecdetseg`。实际FP16 DDF相等教师零项的sum溢出；FP32 criterion修复保留梯度。FP16仍不稳定，BF16 fresh训练稳定，不再尝试其他精度/新机制。
- BF16原probe只读保留，后续恢复比较器修正合法Inf anchor误差。最终恢复 `root-final04` 已通过原1e-4门槛：model/EMA最大差2.3283e-10、optimizer5.9069e-6，RNG与计数一致。不得重跑训练或恢复。
- 已通过恢复的唯一导出checkpoint：`/home/luqie/projects/mmd/runs/research/ecdet_x_migration_20261209/gpu-admission-root-final04/admission_last.pth`，799570757B，SHA256 `7ae0a32ec1ad42be9ca14bdfb70484cf3a9c9bd514fab8578b9af3ea2fd5f8ca`。其 `admission_receipt.json` passed、job exit0；本地 `tx_bf16_final04/` 有完整回执。
- KD真实两臂更新/梯度/状态恢复评估已完成；所有状态/RNG及80输出/70loss exact，但反向非bitwise，旧07 gate仍false，正式full-data trainer/Train1400缓存未准入。见P0报告和KD recovery_decision。禁止重做。
- 激活研究已完成并在main，仅条件性GELU+alpha*x候选；无AP收益证据，今晚不排GPU。

## 当前唯一任务：读取已启动导出结果

MIG=`/home/luqie/projects/mmd/runs/research/ecdet_x_migration_20261209`

- 第一次 `export-root-final04` 在模型前失败 `No module named engine`，旧回执保留。
- 唯一修复：`export_score_archive.py` 的 `from engine.core import YAMLConfig` 前增加 `sys.path.insert(0, str(source))`。没有改模型/数据/训练。
- 修复后已安排 unit `mmd-ecdet-export-root-final05-20261209.service`。
- 代码副本 `$MIG/root-final04-source/export_score_archive_importfixed.py`，只调用同一恢复通过checkpoint。
- 输出 `$MIG/export-root-final05/`，job日志/退出码 `$MIG/export-job-root-final05/`。

先执行只读检查，禁止直接重启：

```bash
ssh -o BatchMode=yes -o ConnectTimeout=10 -o ConnectionAttempts=1 tx 'cat /home/luqie/projects/mmd/runs/research/ecdet_x_migration_20261209/export-root-final05/complete.json; cat /home/luqie/projects/mmd/runs/research/ecdet_x_migration_20261209/export-job-root-final05/exit_code.txt'
```

若尚无complete/exit，查询既有unit状态和stdout/stderr，等待现有任务；勿创建重复run。若出现非本次engine导入的新失败，按最新用户范围保存失败并交付，不再开展修补或研究。

## 成功后的最小交付

1. 仅拉取小型 `complete.json`、`export_receipt.json`、`subset_score.json`、`archive_manifest.json`、`next_stage_handoff.json`、exit和全局 `gpu_budget_ledger.json`，核SHA。不要拉整个runtime源树、权重、799MB checkpoint或tar进Git。
2. 这里固定H600子集最多8图，只证明导出/坐标/统一评分/归档链；不能当完整H600 AP、模型质量或涨分。正式完整H600/Test推理未运行。
3. 更新三个正式报告：`docs/MMD_heterogeneous_response_distillation_20261209.md`、`docs/MMD_activation_expression_research_20261209.md`、`docs/MMD_ECDet_X_migration_admission_20261209.md`；P0/P1已完成，EC补最终实测和今晚方案。
4. EC已测BF16稳态batch2两步0.421/0.420s，50e=35000train calls粗估4.1h；native fit每epoch额外600图FP32 eval，其成本未测，要另留余量；epoch48会回载H600 Best再训2轮，不能称纯连续Final。
5. 今晚10–15h只给方案不启动：先EC BF16+FP32 Loss/1024/b2、原6组LR(2.5e-6/5e-5/5e-4)、50e候选；KD完整双教师缓存30–45m，paired3+3筛选约30–45m，20+20正式仅候补，完整缓存/生产训练器尚未准入，不假称现成可跑。
6. 研究代码/回执正常commit+push personal origin研究分支；仅docs和小回执复制到main工作树，源代码相对链接改为不可变研究commit GitHub链接，commit后 `git push origin HEAD:main`。不得force push或强制合并。
7. 只做报告链接/JSON/差异及产物存在性核对；不新增研究、测试集调参或训练。确认远端ref后给用户短结论，停止工作。

资源/出处：`tx_bf16_final04/admission_receipt.json` 实测CUDA allocated/reserved 4763178496/5293211648B；host cgroup peak5354565632B、MemoryMax8589934592B、swap0。全局预算在 `$MIG/gpu_budget_ledger.json`，所有阶段累计上限600秒、24个训练batch尝试，不重置。最后恢复前70.345秒/13次；导出按全局ledger继续记账。
