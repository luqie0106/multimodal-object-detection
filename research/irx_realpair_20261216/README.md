# 两代 IRX Real 同槽 · 单包生产回执

2026-12-16，北京时间。**生产完整通过；未拉取、未提交，线上结果未知。** 唯一包留天选：

```text
/home/luqie/projects/mmd/runs/production/irx-realpair-hs-20261216a/delivery/results.zip
SHA256 cd00b54af754a7ef1f2ad90730f6b3a16ed5a95d0ff85a50fde57257026c8ca7
```

文件大小 2,497,268 bytes；1,000 个题目同名 TXT，100,000 框、类别在官方 12 类范围内、每图 ≤100，CRC、坐标/置信度合法性以及重新解析逐行一致核验通过。原 61.7% 锚点包 SHA `4c40c712…473a` 未动：原融合 S0 全 1,000 图精确复现，原 Agree20 和 HS 的每图 TXT 逐字节精确回放。续跑后的单包独立于原包，显示线上分不代表预测等价。

## 冻结方案与身份

- 同图同类、两端先固定 floor .001/NMS70、不截断，按 [S-PAIR v1 §2.2](https://github.com/luqie0106/multimodal-object-detection/blob/b3ddd801788f38001404415075f8b9859369b11b/research/practical_ap/SEED_PROTOCOL.md) 配对 IoU ≥.75，按 IoU 降序及固定原生行次序一对一。匹配行按原始置信度加权坐标、分数均值；单边行保留坐标、半分；最终再过 .001/NMS70。只用这一条合成源替换 IRX Real ×2 槽，池总权重 **46.5**，不重复计票。
- 左 Train1400、右 Train2000 的原生 Real 冻结候选分别为 299,997/299,968 行，候选 SHA `a69a0fd2…cb18` / `40d5f65f…eebb`，EMA 35,000 / 50,000 步，并保留相同 1024×1024 BF16 前向/FP32 后处理历史导出口径。本轮无检测器前向。完整 SHA 与来源见 [双源合同](source/inputs.json) 和 [终端证据](receipts/terminal.json)。
- P13-swap3 的原 WBF .75、RealCredit 32 维头 `de8913d3…fc78`、质量 NMS90、SAM33、Agree20、HS λ=.03 / IoU 窗 [.50,.995) / Top100 全保留。冻结 [融合计划](source/frozen-plan.json)、[生产代码](source/) 和 [赛事规则检查](source/RULES.md)。没有外部新数据/服务、手工改单图、测试标签、拟合、筛选或参数搜索。现有权重与 HS 的资格不推断为主办方专项裁决。
- A700 只作调度前置；冻结 B700 正式裁决为 STOP，AP 数组未因报表层恢复改变。它没有参与本生产配方的选择或拟合。本包不改变 S-PAIR 或 A700 的科学裁决，不作为科研或线上收益证据。

## 实测

| 项目 | 读数 |
| --- | ---: |
| 同槽匹配 | 113,190 对 |
| 同槽送入强池 / 其中单边 | 380,454 / 267,461 行 |
| 进入 SAM33 的框 | 99,977 |
| 原图和同一原像素提示的精确缓存复用 | 52,118（左 49,790 / 右 2,159 / 基池 169），占 52.13% |
| SAM 2.1 新提示 / 编码图像 | 47,859 / 1,000，模型 commit `2b90b9f5…` |
| HS 入选 / 主框挤出 | 5,430 / 5,407 |
| 累计 CPU / GPU 持锁 / 服务计时 | 724.487 核秒 / 293.322 秒 / 737.949 秒 |
| 峰值主存 / CUDA reserved / 新增磁盘 | 5.31 GiB / 3.50 GiB / 15,144,113 bytes |

累计含第一次导入失败的 5.922 核秒、7.036 秒墙钟及零 GPU。该次成功完成锚点验证；在候选融合前因项目模块导入路径报错而停。唯一续跑只补齐 `PYTHONPATH`，验证解析确为同一项目 `e05_competition_eval.py`，保留旧失败回执并从未完成的融合接续，没有重放同一锚点检查或再排执行。续跑持久服务 `mmd-irx-realpair-hs-resume-20261216a.service` 17:01:22 至 17:13:33，退出 **0**、无存活 MainPID、真实共享 GPU 锁释放；累计均在原 24 核分、10 GPU 分、32 分墙钟、8 GiB 主存、4.6 GiB CUDA reserved、1.5 GiB 磁盘上限以内。等待前置队列时间不计入服务累计。

[结构化终端记录](receipts/terminal.json) 不包含逐图预测、图像、模型或提交包。它省略内部消息引用；原始完整回执留天选 `complete.json`，SHA `c37433d7eb657ce0df07800fd4c6cd3ed528f1feb338aaf7862e247c73455b9e`，终端验包确认提交 ZIP SHA 与该回执一致。`main` 与旧包均未修改。
