# 队友Claude执行Prompt

请接手已完成工程交付的R39/C4；保持现有1280多模态工作及环境完整。无需重做研究、模型选择或已通过CPU模型检查。本Prompt只交接执行，不授予GPU、训练、依赖安装或外部数据下载权限。

1. 先完整交付1280的训练、推理、评分结果，确认相关进程全部结束，再取得用户或队友对C4及其GPU预算的明确授权。若1280结果支持更有价值的后续路线，报告C4 ready/pending并停止。没有明确授权就不启动准入、训练或排程。
2. 使用独立worktree取得个人origin的`handoff/r39-c4`，严格核对HEAD为`25e24136fbe5b2b7ad0b39ceaa7ff087e86a7a60`。不要切换、reset或覆盖1280工作树，不推upstream。示例：

```bash
REPO=/root/autodl-tmp/mmd
WORK=/root/autodl-tmp/mmd-r39-c4
git -C "$REPO" fetch origin refs/heads/handoff/r39-c4:refs/remotes/origin/handoff/r39-c4
git -C "$REPO" worktree add -b teammate/r39-c4 "$WORK" origin/handoff/r39-c4
git -C "$WORK" rev-parse HEAD
git -C "$WORK" status --short
```

若目录或分支已存在，先检查并保护本地修复，复用已批准提交，不覆盖。

3. 阅读该分支`AGENTS.md`、`docs/MMD_R39_claude_handoff.md`、`docs/MMD_R39_implementation.md`、`docs/evidence/r39/delivery_sources.json`、统一评价合同。完整handoff已有环境盘点、固定资产、GPU准入、两进程恢复、preview、脱离SSH串行训练→推理→评分及故障恢复命令，直接复用。核查当前真实Linux环境，不把历史torch2.1.2或Windows回执当作当前Linux验收。必要兼容修复只处理已出现的根因；安装依赖另获授权，保护1280环境。
4. 固定官方DEIM-D-FINE-X/HGNetv2-B5、指定O365→COCO权重、Train1400/RGB1024/100轮/Final100 EMA。有效batch16，物理batch经真实准入后冻结；b1关闭MixUp而保留Mosaic；官方EMA .9999/warmups1000按成功optimizer更新。保留原生逐微批criterion及实际尾组归一化，不能宣称等价物理batch16。固定25/50/75/100 H600诊断，不据分数选轮、回滚、改EMA或调参。
5. 获准后只补目标侧尚缺的真实环境、FP16稀疏/密集/尾组、AMP跳步、首步LR、显存/速度、两进程恢复及同机同EMA非方形val/export对齐。失败留存原始日志，不自动OOM重试或缩小模型/输入/batch/轮数。每个正式端点立即推理、评分、记录后再做下一项。任务必须独立于SSH/Agent会话，stdout/stderr直接分文件，持久化最终exit code。
6. 原生候选留原序并输出可移植cache/report/身份，统一使用获批基准（默认V16）和固定add4；不传整个C4 checkpoint要求主线重推理，不搜索权重、不用Test1000调参。交付SHA、环境/资产/数据身份、完整日志与exit、显存/时长、恢复证据、Final100 EMA、H600候选哈希和单模/固定融合指标；GPU未获授权则只报告ready/pending。

R38由主线另行执行：`work/r38-c3=ff796c0b73e27ad41dac8a1829a2f85b08fccde1`，实现已集成main。需R34完整生产链（结果审查、候选冻结、必要Test1000、提交交付及全部GPU结束）完成且用户明确授权；R34训练/H600完成不等于放行。不要为R38注册自动接续任务，也不要因本Prompt去操作天选。R38命令和待补真实loader/GPU准入见main的`docs/MMD_R38_implementation.md`。

完成获准范围即交付并停止；不要自动安排所有准备好的路线。
