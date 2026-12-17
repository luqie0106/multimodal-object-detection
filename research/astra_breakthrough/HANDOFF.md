# MMD 天选交接 · 2026-12-17

[核验快照](handoff.json) · [研究上下文](REPORT.md) · [78 配置](queue.json) · [79 配置](transfer/queue.json) · [双池预注册](transfer/PROTOCOL.md)

用户要求接管后即结束，不等跑完。不要重复启动，不自动生产或提交。当前独立分支 research/astra-breakthrough-20261217，从 origin/main f628945 建立。B700 三项联合实测 44.060883% 对 43.301306%，+0.759577 pp。目标为线上至少 62.2%。没有成熟联合结论或新线上成绩。RealHS 61.7% 原包未动。

## 已确认的接管状态

天选用户服务 mmd-training-queue.service 为 enabled、active/running，loginctl Linger=yes，Restart=on-failure。宿主用户目录、脚本、参数、权重和队列全部在天选，本次比对两份 queue.json 与 state.json 中的 spec 完全一致。退出 Mac、SSH 或 Codex 不会结束它们。天选需要保持供电、运行和磁盘可用。原 FIFO 任一前序失败会暂停后续，不能保证硬件故障或断电后自动完成。未绕开此机制。

交接时 76 HX running → 77 已有成熟补导 queued → 78 Dense1400 queued → 79 双池联合 queued。分层融合由原任务负责。78 不以 79 评分或 77 科研结论为入场条件。79 依赖 77 封存的原生资产及其预算回执，排在 78 后。两个 spec 的 gpu=false 只表示外层 FIFO 不重复持锁，78 的 train_formal.py、79 的 control.py 自行取得同一共享锁。79 的子服务 mmd-astra-k-transfer-20261217a 要轮到执行时才创建。

天选路径基准为 ~/projects/mmd/runs/research。

|任务|相对路径|核收入口|
|---|---|---|
|77|mature-replay-20261217a/stage2|complete.json、exports、results/primary-metrics.json|
|78|astra-dense1400-20261217a|fifo/train_export.result.json、fifo/fixed_pool.result.json、train/run_receipt.json、train/epoch_log.jsonl、train/final.pth、train/final-native-ema.pth、train/final_export、fixed_pool/complete.json|
|79|astra-k-transfer-20261217a|fifo/dual_factorial.result.json、complete.json、crop.json、inherited.json、points.json、factorial.json、逐臂 JSON|

78 的 7 小时上限由 timeout 25200s 对训练含导出执行，8 GiB 为批准的磁盘预算，按历史同配方约 6 GiB 加新增 EMA 估算，未设独立文件系统配额。内存沿用服务 10 GiB、零 swap。原生全量 Final50、BF16、Train1400、E05 与 P2E2/P13E2 固定池。只支持轮界 last.pth 恢复，导出失败复用 Final。79 扣除 77 已耗预算，必要时使用额外批准 30 分钟。只补一次 A700 固定窗，预计算 577 窗，GPU 锁上限 180 秒。79 使用 6 GiB、零 swap、CPU 评分单核。独立脚本保留原 25 路五折信用及后端，仅检验 S0。先读两张八格表与各对照，检查选型反转。不得把缺项当零，不以 B700 决定最终生产。

## 下次会话只读核收

```bash
ssh tx 'cd ~/projects/mmd && systemctl --user is-active mmd-training-queue.service && python3 -c "import json; q=json.load(open(\"runs/ops/training-queue/state.json\"));print(q[\"paused\"],[(i,t[\"spec\"][\"id\"],t[\"status\"],t[\"stage\"],t.get(\"exit_code\")) for i,t in enumerate(q[\"tasks\"]) if 76<=i<=79])"'
ssh tx 'cd ~/projects/mmd/runs/research; for f in mature-replay-20261217a/stage2/complete.json astra-dense1400-20261217a/train/epoch_log.jsonl astra-dense1400-20261217a/fixed_pool/complete.json astra-k-transfer-20261217a/complete.json astra-k-transfer-20261217a/factorial.json; do if test -f "$f"; then echo "$f"; case "$f" in *.jsonl) tail -1 "$f" ;; *) cat "$f" ;; esac; fi; done'
```

宿主日志用 journalctl --user -u mmd-training-queue.service -n 30 --no-pager。各任务本地 fifo/ 下按阶段区分 .stdout.log、.stderr.log、.result.json。79 另存 crop.log、crop.err、score.log、score.err。缺结果先看队列和前序退出状态，禁止自动重跑。两个池使用相同 H600，最终取舍留给后续会话。
