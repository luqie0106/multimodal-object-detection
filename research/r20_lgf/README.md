# R20 LGF（仅 Tier 1）

独立分支 `research/r20-lgf-20261215`，原始协议与修订：[FREEZE.md](FREEZE.md)，[首次资源停止及批准后重启](ADMISSION.md)。激活阶段不代表已完成，实测结果以终点记录为准，不接生产。

## 执行

天选根目录 `~/projects/mmd`，`d=runs/research/r20-lgf-20261215a`，代码位于 `$d/src`；其余文件均在独立任务目录内。仅沿用已有原生环境。

- `assets.py` 复用 C-3R A/B 与 R19 F_A，核实来源并准备独立数据链接。RF 1.12.1 的导出根也必须有 train 清单，全部指向 A。
- `bash "$d/src/queue.sh"` 仅由共享锁下的用户级 systemd 执行（当前 `mmd-r20-lgf-20261215c.service`，invocation 525b821e3db44c638856e7ac69b0f6ca）。D→导出+评分→R→导出+评分；累计预算见 `cost.tsv`，当前阶段起点 `active`，训练时钟 `{D,R}/curve.jsonl`。正式终点和各导出清单存在时不重跑。非正常中断先核对已耗，不能删除预算账本。
- 已启动 `mmd-r20-lgf-cpu-20261215a.service`（invocation 9c4e2d732eda403581645081251c5002）：`bash "$d/src/cpu.sh" 435310` 用 pidfd 等待上述 GPU 队列主进程，不抓卡，不轮询。GPU 队列失败或导出不全则不做拟合；单模落后>12 pp 时须先有实质排查回执。成功后自动跑 `run.py`，逐级记录 `results/lgf.json` 与 `train.json`，三种子模型、预测坐标、600次场景抽样分布保留在天选。D1 未晋级停止；若 W3 为正而未晋级则仅做预登记 LC50 判读。G-C 通过才由 `pool.py` 执行 D4 与 D4′。CPU 主段按进程总 CPU 秒（含准备、评分，不只是拟合）硬限，保留60秒余量；D4 分段墙钟硬限。若工程故障，复用同协议已完成种子与完整读数，前段退出后从未完成阶段续行。
- `selfcheck.py` 是合成小样本回归测试（5 epoch，5次抽样，临时目录），覆盖实际 WBF、五折、全B同构拟合、单种子及平均Δ、控制及评分接口；不作为任何 AP 证据。合成实测还验证 D4 两个可映射成员+1个未映射成员，零初始化权重守恒最大误差 1.66e-8。实际强池一致性仅在通过 G-C 后核验。

检查命令（Mac，只读）：

```sh
ssh tx 'cd ~/projects/mmd/runs/research/r20-lgf-20261215a; date -Is; tail -4 queue.log; cat cost.tsv; for f in active D/curve.jsonl R/curve.jsonl cpu.log cpu-exits; do if test -s "$f"; then echo "$f"; tail -1 "$f" | cut -c1-360; fi; done'
```

## 资产验收与工程恢复

[D_A 及 B700 互补诊断](evidence/da-accept/README.md) · [R_A 与累计 GPU 成本](evidence/rf-accept/README.md) · [D1 单种子边界中断与 CPU 服务 b 续行](evidence/cpu-recovery/README.md)。

**最终科研结论：[D1 结果及反向审计](RESULT.md)。** 按冻结协议止于 G-A，不启动 D2–D4′。
