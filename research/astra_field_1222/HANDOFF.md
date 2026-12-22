# Dot Astra 接管

私有分支 `research/astra-field-20261222`，基点 `5efa0503f2e2848aa3d704bc923fda50566a8293`。代码与首批证据提交 `e3a0453b4e23213d93b5db554970651290249f6e`，后续审计和报告见分支最新提交。天选项目 `/home/luqie/projects/mmd` 的 Git HEAD 不代表此次部署，实际执行下方 D/src 的快照。独立文档重构在 main `8834ce8268ff6cf7da3a93c692ed0c659f19b128`，研究没有合入 main。

- 研究盘根目录 D 为 `/home/luqie/.local/share/mmd-q-ssd-20261221/astra-field-1222`，冻结依赖和特征在 `/home/luqie/.local/share/mmd-q-ssd-20261221/codex-new-boxes-1222`。只读 COCO donor 为 `/home/luqie/projects/mmd/runs/research/astra-profile-cpu-20261221a/73cbd019.pth`，H 父头为 `/home/luqie/projects/mmd/runs/research/astra-mask-vanilla-extend-prep-20261221a/formal/E5-vanilla.pth`。原 A 父头为 `/home/luqie/.local/share/mmd-q-ssd-20261221/codex-new-boxes-1222/out/landing/epoch-10.pt`。
- D/out/B 和 D/out/H 的 `epoch-5.pt` 分别保存 JDKS、JDK。D/out/parts、D/out/conditional、D/out/conditionalH 的 `epoch-10.pt` 分别保存 UTZ、ANQ、NQ。40 份轮末断点全部保留。各目录首次训练、恢复和原生发布记录为 fit-1.json、fit-5.json 或 fit-10.json、sealed.json。可恢复至下一轮首批。没有 GPU 训练、GPU 断点或半轮恢复承诺。
- D/ir 保存 290 图原生提议及检测，D/out/irH/pre 保存 600 图原生提议、原始张量和发布结果。D/out/irH/aux 为独立 V/I/M，D/out/irH 为 OV/OI/OM 三个联合流。D/out/partsH 包含 J/D/K/Y，D/out/conditionalH 包含 N/Q。每组的 single/diagnostic.json、pool/summary.json、pool/diagnostic.json 分别表示单模、双池 E05、同 GT 记账。未开始的阶段没有对应文件。实际 JSON、逐图预测、NPZ、原始输入与日志留在天选。
- D/af22-*.log 与 [执行汇总](evidence/out/execution.json)保留真实状态。出错单元 fields-b、replay 及空脚本 replay2 已被后续快照取代，不重启。目录中的 train_job.sh 为失败版本，实际成功的是 train_job2.sh。研究分支保留失败脚本于 failures/。原生头的依赖通过 env.sh 指向前轮目录，直接使用远端已部署路径。脚本使用绝对位置调用 env.sh，避免切换工作目录后丢失入口。

## 历史续跑边界（已完成，不要重复启动）

原恢复合同已执行，正式结果及退出回执见 [IR_FINAL.md](IR_FINAL.md)。以下仅保留当时的恢复依据。

在 45 分钟节点前优先封存。没有继续排队的 GPU 工作。红外三臂只欠完整成熟池回放，已保留盲发布和独立评分，不需要重训、重导或重算单模。等用户要求继续时，先检查现有单元和产物。以下在 tx 执行，第一段只读。

```bash
D=/home/luqie/.local/share/mmd-q-ssd-20261221/astra-field-1222
cd "$D" || exit 1
findmnt -T "$D"
df -h "$D"
systemctl --user show af22-cond-pools.service af22-ir-pools.service -p LoadState -p SubState -p Result -p ExecMainStatus
ls out/{partsH,conditionalH,irH}/pool
tail -n 8 af22-cond-pools.log
```

仅在用户要求继续、研究盘挂载和余量成立、共享 replay 锁可用、未有同一工作时执行第二段。原回放器对 CPU 6 有约束，入口已设置。三臂按实测约需 9–15 分钟，低优先级下可能更慢。

```bash
test ! -e out/irH/pool && test -s out/irH/single/diagnostic.json && bash src/follow_job.sh ir-pools irH
systemctl --user show af22-ir-pools.service -p SubState -p Result -p ExecMainStatus
tail -n 8 af22-ir-pools.log
```

若 `before-labels.json` 已完整封存但评分中断，用新的单元名传 `irH resume` 给 follow_job.sh。若只剩诊断，用 `bash src/dispatch.sh ir-audit mature irH`。不得在已有完整输出上重跑，也不要覆盖失败现场。当前无任何制作提交包或访问测试集的授权。
