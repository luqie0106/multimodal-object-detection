# R15 实验台账

## 记账规则

正式平台成绩仅用户反馈：V09 56.6%、13/111、2026-11-29 00:22。下表技术准入不是正式比赛成绩。Windows原始时钟独立保留。R14三个独立报告/台账与交叉审查已读取；不重新开展其权重搜索。

| ID | 状态 | 配置/范围 | 原始证据 | 结论 |
|---|---|---|---|---|
| R15-REF | 完成 | 历史RF M1024/b2/a8、100轮曲线 | `runs/ops/r15-preparation/rf_medium_*` | loss下降且H600 AP50轮后回落；过拟合是相容假设，非确定根因；不外推Large100必退化 |
| R15-SCORE-01 | 失败保留 | 固定V09全H600回放 | Windows `runs/ops/r15-preparation/scorer.stderr.log` | 历史保存预测不适用新导出严格geometry验证器 |
| R15-SCORE-02 | 通过 | 同上＋旧RF原槽位替换 | `runs/val/mmd-r15-score-acceptance/score-retry/report.json`，Mac摘要`runs/ops/r15-preparation/scorer-acceptance.json` | V09五指标/逐框复现，原槽位同候选评分完全相同；不含新模型成绩 |
| R15-RFL-PREP | 通过 | 官方2026 Large、公开COCO、复用RF环境 | `runs/ops/r15-preparation/`；权重SHA见准入报告 | MD5、SHA、源码pin已核 |
| R15-RFL-SMOKE-01 | 失败保留 | Job20261128-234626 | `runs/val/mmd-r15-jobs/job-20261128-234626/` | 官方GradAccumAlignedDataset1408与唯一Train1400区分；修正验收断言，未改采样配方 |
| R15-RFL-SMOKE-02 | 通过 | Job20261128-234914，完整100轮调度中epoch1→恢复epoch2 | `runs/val/mmd-r15-jobs/job-20261128-234914/` | 主退出0；324.14/324.05秒，最大reserved2678MiB，恢复及24图导出双评分验收通过 |
| R15-DV2-PREP | 通过 | 官方DINOv3-L1024、Train1400、100轮 | Windows `runs/ops/r15-deimv2-preflight/unused/preflight.json`；Mac `runs/ops/r15-preparation/deim-preflight.json` | 数值加载796张量/13许可缺项、32,459,482参数；未把CPU成功冒称CUDA准入 |
| R15-DV2-SMOKE-01 | 失败保留 | Job20261129-000456，1024/b2/a8，32图增强探针 | `runs/val/mmd-r15-jobs/job-20261129-000456/` | 初始AMP跳步导致两更新门槛未满足；reserved4944MiB，非OOM |
| R15-DV2-SMOKE-02 | 通过 | Job20261129-000712，每增强阶段128图/8边界＋完整epoch1→恢复epoch2 | `runs/val/mmd-r15-jobs/job-20261129-000712/` | 主退出0；强增强峰值5048MiB；两整轮603.63/605.15秒；导出/评分通过 |
| R15-QUEUE-DRAFT | 已停止75 | Job20261129-001234，尚在等GPU锁 | `runs/val/mmd-r15-jobs/job-20261129-001234/` | 正式开始前补恢复曲线归档；无训练步被终止，不冒称已正式启动 |
| R15-QUEUE-FINAL | 已启动 | Job20261129-003315，RF Large100→逐项评分交付→DEIMv2 Large100→评分交付 | `runs/val/mmd-r15-jobs/job-20261129-003315/` | 两项匹配准入；无硬截止；Full后续按独立结果另定 |

运行目录和阶段退出码是状态原件；正式训练、评分及最终准入后继续追加本台账。原始产物均在Git忽略的runs/weights中；V09冻结配置、提交ZIP及审计未修改。
