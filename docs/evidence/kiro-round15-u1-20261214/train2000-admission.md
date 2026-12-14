# Train2000 独立准入审查｜2026-12-14

审查对象：主仓 feafd4c200e12ce4210cdd615ec058f84f553519 的 train2000-proposal.md，提案 SHA256 f63846983c8667a3ea92e79d8d5a8c5fb24345ed00a00f222b2f56a71e201fbf。独立对照天选历史运行源码与回执。**选型及配方有条件通过；现有入口不可直接运行，未签发开训许可。** 负责人批准前不启动或排队任何 GPU 工作。本次仅查看代码、配置和已有科研/生产回执，未读取测试数据、未改源代码、系统或生产资产，未做 GPU 试跑。

## 一、投资判断

若愿意为未量化的上行机会投入约 6 小时卡时，只选 IRX-X Train2000 Final50 一次；另一合理选择是直接保留 61.7%，不训练。Real 和 Zero 两包同为 61.7%，是同一权重两种输入，不能算两次独立胜出。无 HS 均仅 61.2%，原 RGB Full 槽带 HS 为 61.6%。H600 的真实 IR 低于黑 IR 与置乱 IR，双代理同槽提升仅 0.0144/0.1039 pp，AP90 反向。因此理由只是当前最高分配方仍有一个只用 1,400 图训练的槽，可以低成本改成全量；不是 IR 有效，不代表再涨 0.1 pp，更不能预测越过 62%。额外样本可能降低该槽与其余 Full 亲本的互补性。

已有 ECDet RGB、RF、C4 有效全量资产不重训。R45 旧池加成员收益不能等同于当前同槽全量替换收益；9,000 步按历史速度约 75–80 h，C3 约 23 h，RPSB/RGB 还涉及已有 1,400 图曝光不均，均不优先。无第二项自动候补。依据主仓 docs/evidence/{r12-irx-20261213,full-production-20261213}/，以及当前提案对历史曲线的盘点。

## 二、实际阻断及最小处置

以下是历史组件**直接拼接**会触发的问题，并非已经运行过的新训练缺陷。以天选项目根为基准：I=runs/research/irx-r12-20261213a/source/research/ecdet_long_20261211，F=runs/production/train2000-20261212/deploy-47cbc0e，P=runs/production/irx-fixed-20261214b/source。

1. **训练入口未适配。** I/admission_core.py:433–454 拒绝 H600 重叠，formal_loop.py:167–170、train_formal.py:348 仍绑定 1,400/700/35,000。若复用 irx_check.py:19 也须更新实际规模。反过来直接调用 F 入口不会安装 IRStem。仅在独立新运行中保留 I 的六通道构建、初始化及 G0，移入 F 的全量清单/时钟、禁用 H600 选轮及显式 scheduler 记录（F/train_formal.py:245–254），不要串回旧 35k 科研评分。
2. **新增核实的收尾接口错配。** 实读旧 RGB Full 与 IRX 两份 complete.json。F/record.py:12–27 只把 EMA 次数放在 checkpoints["final.pth"].ema_updates，缺顶级 exit_code、final_sha256、ema_updates。P/export_test1000.py:42–46、75–80 直接读取三者。仅把 35k 改成 50k 仍会在训练后导出时 KeyError。新收尾必须从训练进程的真实退出码、实际终点 SHA 和 checkpoint EMA 计数生成兼容回执，或按等价证据适配消费端；不能预填成功或删掉身份校验。另同步 P/produce.py:83–86、sam_agree.py:66、hs.py:36 的 35k 及历史身份绑定。用两份旧回执在 CPU 做一次无测试数据的字段与时钟对接即可，勿为此复跑旧任务。
3. **恢复的实际条件。** I/train_formal.py:239–257、原 engine/solver/_solver.py:86–107,140–161。只允许同运行已完整写入的 epoch 边界 last，要求 raw、AdamW、EMA、RNG 及配置/绝对步一致。上游缺键时可能仅提示或重置 EMA，不能把无异常当作完整恢复；比对实际七组和生效配置，不能只靠包含其他 YAML 的外层文件 SHA。FlatCosine 用原始七组 base 和绝对步重建，恢复首批用已保存 LR，不再做 fresh G0。不承诺任意批次精确重放。尚未实测新入口恢复。

## 三、独立复算与验收边界

- I/train_formal.py:263–285,328–348、irx_data.py:102–113、历史 train/run_receipt.json：采用既有官方 O365→COCO 权重 be9c77cd…，重建类别/DN，不接旧终点；先零初始化 IRStem，再建 optimizer、EMA。七组张量数 56/109、131/229、6/5、1，共 537；base 分别 2.5e−6（含 Projector）、5e−5、5e−4、5e−5（IR）。不提 LR。b2/a1，1024，BF16、FP32 loss、scaler 关闭。获批后沿用 G0 计入第一步，确认 IR 梯度非零有限及首次 EMA。
- 固定 EdgeCrafter engine/solver/ec_engine.py:39–95、optim/lr_scheduler.py:26–35,54–83 和两份 epoch_log.jsonl 一致。优化后调度，第 1 次 base，第 2 次为零，第 3 次为 base×(1/2000)²；Adam、EMA 均推进，不能补一步。50×1,000 次调用，49,999 次非零 LR。零基 e0–23 Mosaic、e24–47 ZoomOut/IoUCrop、e48–49 关闭强增强仍有翻转，见 data/transforms/container.py:79–101。Full 维持样本曝光与同源 RGB 日程，不是证明最优；累计 LR 暴露增约 45%，警惕过拟合和遗忘，不追加轮次。
- 历史 IRX 14,474s×10/7≈5.74h，对照 RGB Full 19,941s≈5.54h；5.5–6.5h 可信，历史 reserved 5,206/5,122 MiB 不等于本次保证。首两轮外推明显超 7h、安全或语义异常则在安全边界停止报告。另计工程 1–2h、收尾与获批生产 0.5–1h（旧两输入含 SAM GPU 阶段约 554s、CPU 融合约 146s/臂），预留截止前至少 48h。
- **完成定义**：实际退出 0，连续 e49，optimizer/EMA/绝对时钟 50,000，final.pth 的 EMA 严格加载与 SHA 回执完整。H600 全部已入训练，不是独立验证，不以训练 loss、H600 或榜分挑轮。若负责人另明确批准固定生产，Real/原像素黑 Zero 各一次，P13-swap3 ×2 等槽替换、总重 46.5，不追加 ECDetFull；只复用同图完全相同的 SAM 提示，保持 SAM33+Agree20 与原 HS，保护旧 61.7% 和 61.2% 包。多假设资格不能由本审查背书。不自动提交、调参或启动下一项。
