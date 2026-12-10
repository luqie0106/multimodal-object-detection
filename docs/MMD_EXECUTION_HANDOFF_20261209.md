# MMD 2026-12-09 独立执行与故障接管

本文件面向 Codex／Claude 接管。用户已授权当前固定协议执行、科研代码提交推送和报告归档到个人 origin/main；无需等待用户下课。不要重训 Score-only 3000，不启动其 12000 分支，不访问 Test1000，不重做已完成 P1 特征／拟合或 Corners 训练。所有数值工作仅在 tx。

两臂 Corners、P1 和旧 Sidecar 诊断均已完成；tx 收尾校验通过。当前 Corners 配方没有在 Off、负控制和同容量 RGB 全部对照上建立一致的高 IoU 定位增量，因此不晋级长训或生产融合。只换框分解和固定匹配四边统计共同用于解释，不能因某个 AP 阈值单独改善就宣布有效。

当前原任务与新增混杂修正均已完成：Corners IR/RGB各3000步、全部三种预测分解评分、原P1与修正版P1、旧Sidecar诊断，以及YOLO26相对当前强池的覆盖检查。所有科研计算和tx收尾 exit=0，GPU已释放。没有挂起的训练，没有自动LoRA或P2启动器。

P1 不能作为 IR 阴性：120 次拟合中 37 次未收敛；CPU 坐标图测试确认原 ROI sampler 相对原生 patch 中心向右／向下各偏 8px。原实现及固定协议结果均保留，未因该发现重复全量提取。RGB+IR 没有超过 RGB 的主要点指标，P2 原晋级门为 false。现有证据也不足以自动准入 IR 顶部 LoRA，未启动 LoRA 或其他架构训练。用户给出的三小时空档不是放宽这些科学准入门的理由。

## 立即核对的真实资产

- tx 主目录：`/home/luqie/projects/mmd`。
- Corners：`runs/research/query_ir_20261208/corners-20261209/`。
- P1：`runs/research/align_next_p1_20261208/`，查看 `results.json`、`complete.json`、`final.json`、`gpu_ledger.json`、`sampler_coordinate_audit.json`、`p2_decision_20261209.json`。70 个特征分片与 OOF 缓存都在此目录，不能删除或重新提取。
- Score-only：`runs/research/query_ir_20261208/night-01/`；`recovery_audit.json` 已逐项校验 Final／候选／评分 SHA。
- 旧 Sidecar 诊断：`runs/research/query_ir_20261208/sidecar-diagnose-20261209/work/results.json`。
- 隔离部署代码：`runs/research/query_ir_code_20261208/`。不要用 tx 主工作树的 Git 状态判断该隔离副本；tx 主树有大量既有改动，禁止清理、reset 或覆盖。

```sh
ssh tx 'systemctl --user status mmd-query-ir-corners-pair-20261209 --no-pager'
ssh tx 'cat ~/projects/mmd/runs/research/query_ir_20261208/corners-20261209/launcher-logs/phase2.exit_code.txt'
ssh tx 'cat ~/projects/mmd/runs/research/query_ir_20261208/corners-20261209/corners3000-rgb/train/status.json'
ssh tx 'cat ~/projects/mmd/runs/research/query_ir_20261208/corners-20261209/corners3000-rgb/export/status.json'
```

根 `status.json` 的阶段可能落后于子阶段；必须同时看子目录、进程和退出码。每个训练臂必须先完成 export、full／score_only／box_only 三份 score 和 archive，再下一项。

## 脱离会话的收尾与发布

- tx 收尾 unit：`mmd-query-ir-finalize-20261209.service`。只等待原配对链，绝不重新启动训练／推理／评分。
- 入口：Corners 根目录下 `delivery-code/after_pair.sh`；固定 CPU 汇总器和模板也在 `delivery-code/`、`delivery-templates/`。
- 收尾日志：`finalizer-logs/{stdout.log,stderr.log,exit_code.txt}`。
- 完成文档包：`delivery/docs/`，哈希清单与完成状态为 `delivery/complete.json`。
- Mac 发布任务：`local.mmd.closeout.20261209`，由 launchd 启动，程序位于 `/private/tmp/mmd-query-ir-20261208/research/query_ir/publish_delivery.py`，用 `caffeinate -i` 在任务期间避免自动闲置睡眠。它与 Agent 模型连接无关；Mac 手动关机或合盖仍可能推迟推送，但 tx 文档包和全部计算不受影响。
- Mac 日志／状态：`/Users/hualaiwu/Documents/mmd/runs/research/mmd-autonomous-closeout-20261209/`。
- main 独立发布工作树：`/private/tmp/mmd-main-report-delivery-20261208`。只允许改本报告、此交接和 `docs/evidence/ir_corners_20261209/`；禁止合并或覆盖其他 main 工作树历史。
- 推送成功：Mac `complete.json` 记录 main commit，随后复制到 tx `delivery/published.json`。若缺失，先检查真实远端 `origin/main` 与 Mac 回执，不能把计算完成等同于已推送。
- 发布仅限既有个人仓库 `git@github.com:luqie0106/multimodal-object-detection.git` 的 main；不改 upstream，不 force push。tx 没有配置可用的 GitHub SSH 主机校验，本轮未向 tx 复制私钥。

```sh
ssh tx 'systemctl --user status mmd-query-ir-finalize-20261209 --no-pager'
ssh tx 'cat ~/projects/mmd/runs/research/query_ir_20261208/corners-20261209/finalizer-logs/exit_code.txt'
ssh tx 'cat ~/projects/mmd/runs/research/query_ir_20261208/corners-20261209/delivery/complete.json'
launchctl print gui/$(id -u)/local.mmd.closeout.20261209
cat /Users/hualaiwu/Documents/mmd/runs/research/mmd-autonomous-closeout-20261209/status.json
```

收尾失败时只修复汇总／文档／发布，复用既有训练、候选和评分。若训练链失败，先读取 `launcher-logs/phase2.stderr.log`、对应子日志及 `last.pt`，确认是否已完成；未查清前不重启。代码已有成功阶段复用保护，但不得用新 updates 或不同 config 强行 resume。

## 代码和科学边界

- Query/Corners 训练实现：`e63ec47`；汇总／说明：`fc93541`；后续独立收尾代码在同一 `research/query-ir-residual-20261208` 分支。
- P1/P2 恢复：`2c6fa2f`；完整特征免 GPU 复用保护：`421fc70`，分支 `research/cross-modal-alignment-20261208`。
- 正式报告：[MMD_IR_semantic_and_corners_20261209.md](MMD_IR_semantic_and_corners_20261209.md)。小回执位于 [evidence/ir_corners_20261209](evidence/ir_corners_20261209/)。
- P1 累计 GPU 计费 617 秒，原预算 900 秒；不擅自遗忘旧 OOM 的 239 秒。
- Corners 参数固定为 1024、batch2、accumulate1、两臂各 3000 更新；原生 query 上的分解区分分数与框。RGB 母体见过 Train1400 标签，fold 0 的 84% 左右成绩不是完整模型独立泛化成绩。
- 当前线上 60.4% 未改变。没有新增 Test1000 导出、线上提交或自动生产替换。


## 14:03 JST 新增授权后的修正任务

用户在原三小时窗口内授权排除 P1 坐标和收敛混杂。旧任务已全部完成并推送 main `b80b63d`，新的修正合同见 [MMD_P1_confound_correction_20261209.md](MMD_P1_confound_correction_20261209.md)。独立 systemd unit 为 `mmd-query-ir-p1-corrected-20261209`，产物为 `runs/research/align_next_p1_corrected_20261209/`；只修 patch 中心、使用收敛的相同正则/OvR 目标，不调整数据、donor 或评价。尚未授权通过证据门启动 LoRA，需看实际修正结果。校园网不稳定时只重试读取，不能把 SSH 失败当任务失败。查询使用 BatchMode、ConnectTimeout=10、ServerAliveInterval=5、ServerAliveCountMax=2；不要重开已经存在的 unit 或阶段。


修正探针已完整结束，exit=0。修正版本仍未通过原条件增量门。结合完整 Corners 无收益，本次不自动启动 IR 顶部适配；若拟合全收敛，结论仅约束该冻结表示与线性读出。
详细数据见 `MMD_P1_confound_correction_20261209.md`。修正代码及结果目录不可覆盖。


## 最终关闭状态（2026-12-09，原窗口内提前完成）

- `origin/main` 已先后收到完整Corners报告 `b80b63d`、修正协议 `8addb06`、完整修正P1报告 `23de15a`。最终路线报告及本交接另作一次main文档提交；以远端最新main为准。
- 修正版P1：120/120折收敛、原目标最大梯度1.08e-6；RGB分类79.3761%，IR49.5608%，RGB+IR76.0867%；Real−Shuffle分类差+0.6728pp、95%CI跨0；Real−RGB −3.2895pp。二分类RGB AUC97.5933%，RGB+IR97.5108%。原增量门仍未通过；不是IR完全无信息的结论。
- Corners和修正P1没有支持新增检测收益。P2与顶部LoRA均未启动；不因剩余窗口而追加训练。
- 其他路线实际检查：YOLO26在V35–V38+R45原始输入池外仅新增0/3/12/7个GT（IoU .5/.75/.9/.95），不支持重训相同YOLO26s。高IoU共同缺口主要涉及中大目标，但历史RGB边界头和坐标选择已失败；没有足够依据开放新的GPU任务。详见 [MMD_score_route_triage_20261209.md](MMD_score_route_triage_20261209.md)。
- 修正研究收尾与发布均完成。Mac publisher receipt：`runs/research/mmd-p1-corrected-publish-20261209/complete.json`；tx镜像：`runs/research/align_next_p1_corrected_20261209/delivery/published.json`。旧Corners同样有独立发布回执。
- 校园网超时只影响读取和传输；systemd从未因此重启计算。单压缩包传输＋SHA核验已部署并成功。交接时先查真实完成标记，不重跑。
- 代码分支：`research/cross-modal-alignment-20261208`（P1恢复、修正、强池检查）和`research/query-ir-residual-20261208`（Sidecar、Corners、独立收尾和发布）。报告链接中的结果与独立分支源码可复现；全部大产物留在tx忽略目录。
- 最后资源快照：GPU无计算进程，MemAvailable12759MiB，memory PSI avg10=0；不扩大Swap。线上60.4%未改变，未进行Test1000推理、调参或提交。
