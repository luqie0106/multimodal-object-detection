# ECDet-X 正式结案（2026-12-10）

`formal-final-20261209a` 已完成并通过本次只读 CPU 资产核验。未重训、未重新推理、未读取 Test1000。

- 完整 epoch 0–49，50轮；进程退出码0；optimizer/EMA 调用均为35000。含1次零学习率 optimizer 调用，34999次非零学习率调用，不将35000称为实测有效参数更新数。
- 官方预训练非head初始化；RGB1024、batch2、BF16。连续 Final EMA；50轮均未回载Best。
- `final.pth`、`last.pth` 均为last_epoch=49、EMA updates=35000；775个EMA状态张量的逐字节指纹相同：`12c676fbce504041d27ac1698cd7c58d3fbd0c0bb1a18ce7341589dda3fdf21a`。文件包含不同保存时间，文件SHA不同不表示EMA不同。
- H600候选均完整600图，raw与NMS图像ID/文件名完全对应；raw 179987行（每图≤300），NMS 60000行（每图100）。与冻结H600清单的对应核验随融合输入检查保存。

| 评分视图 | mAP50–95 % | AP50 % | AP75 % | AP90 % | AP95 % |
|---|---:|---:|---:|---:|---:|
| 主口径 NMS70 Top100 | 56.651796 | 82.837648 | 58.979036 | 26.254538 | 10.874979 |
| raw Top300由评分器截Top100（诊断） | 56.816656 | 82.953947 | 59.264642 | 26.328411 | 10.881300 |

统一评分：`e05_competition_eval.score_competition`，类内NMS IoU .70、confidence .001、最终Top100；600图、4028GT。raw诊断与主口径分开，不混报。

## 归档清单

资产保留于天选原运行目录，不上传权重、预测或原始日志。完整绝对路径、文件大小、SHA、初始化来源与评分明细见[机器回执](evidence/ecdet_closeout_20261210/receipt.json)。

| 文件 | 字节数 | SHA256 |
|---|---:|---|
| `final.pth` | 799575106 | `3359122db844dfe45df396a72304b51831f56e6c7722b888bd6e5a176f0ece4b` |
| `last.pth` | 799575106 | `66ac77ff42319c0277765091e411c60962dec757aad32a4368ed4741ed92ec7e` |
| `final_ema_h600_raw_top300.json` | 19808513 | `ce201580dae3ba6c176811f4306c4f6ba2fb4e6d74d5b40ba21dcc9121e19dc0` |
| `final_ema_h600_score.json` | 14879 | `0482ef37dfbc22261c0addf9cb0daa41a33562006eb2850b0be2079e245cf9c9` |
| `final_ema_h600_nms70_top100.json` | 6598516 | `fd60a16a259f719c91013a49b116eff1ce892f63eb3c2ee09a20e18ecd49e215` |

训练原始资产：`tx:/home/luqie/projects/mmd/runs/research/ecdet_x_migration_20261209/formal-final-20261209a`。核验目录：`tx:/home/luqie/projects/mmd/runs/ops/ecdet-closeout-fusion-20261210/`。

首次结案脚本仅在标量张量指纹序列化处失败（尚未写成功回执），修正读取脚本后通过；原失败stderr保留。未修改正式训练器或历史回执，不扩展恢复工程审查。

结论：ECDet-X训练与H600导出正式结案；单模56.651796%不证明强池增益，后续只使用已有候选开展冻结配方CPU融合。
