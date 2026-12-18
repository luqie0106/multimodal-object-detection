# SAM Weight｜生产核查完成，H600 回放待前序释放

## 生产链路证据

[当前 61.7 RealHS 线上回执](https://github.com/luqie0106/multimodal-object-detection/blob/f6289452a72cd1396afdca45afb356f7be72dc63/docs/evidence/r12-irx-20261213/production/online.json) 锚定 ZIP SHA256 `4c40c712141d2b979ea98515d959c297d7e3f609cf71314f42cab1250ec5473a`。模型是 [SAM 2.1 Hiera-L](https://github.com/facebookresearch/sam2/blob/2b90b9f5ceec907a1c18123530e92e794ad901a4/sam2/configs/sam2.1/sam2.1_hiera_l.yaml)，原图 RGB、候选框单提示、每提示单掩码；不是 SAM 3。其[原论文](https://arxiv.org/abs/2408.00714)验证交互式分割，不给检测框线性混合设置推荐剂量。

1. [实际生产源码](https://github.com/luqie0106/multimodal-object-detection/blob/dc87f9b27e36f4efa2faca2d095a496156323ae4/research/irx_fixed_production/sam_agree.py) 在原冻结融合/RealCredit/去重/Top100 之后，对合法且非空 mask 的每条边，仅当 prompt→mask 位移绝对值 ≤原框该轴长的 10% 时应用 S2 半步，再从原框向 S2 取 .33。**生效方向是 16.5% 的原→mask 位移，每条边最大为原框该轴长的 1.65%**，不是掩码框占 33%。
2. 原 prompt 和原 mask 框 IoU 为 q（空掩码令 q=1），Agree20 固定 \(s' = s-0.20\max(s-.001,0)(1-q)\)，不依赖混合后的坐标。随后按分数稳定排序。
3. [实际 HS 入口](https://github.com/luqie0106/multimodal-object-detection/blob/dc87f9b27e36f4efa2faca2d095a496156323ae4/research/irx_fixed_production/hs.py)以当时的主框为参照，从同提示原掩码构造备用框：IoU 在 [.50,.995)、合法且有限，备用分数 .03×该主框分数，主框与备用框稳定截 Top100。调 alpha 会改变少量 HS 准入，必须一起重走，不再重复上游 NMS 或 WBF。生产中 HS 读取中间 8 位小数 ZIP；历史 H600 评分用冻结 JSON 的全精度，若批准生产须复现原始 ZIP 的序列化口径。
4. 历史生产回执记录该链 99,980 主框和 15 空 mask，生成 94,522 个可用 HS、5,426 个入席、5,406 个主框被替换；原 Agree 发射 3.52 秒，HS 回放 6.94 CPU 秒。仅改混合量不改变原图、原 S0 或提示，可全复用现有缓存；若另批打包，建议预算 CPU 2 核分 / 墙钟 4 分 / RAM 2 GiB / 零 GPU，前提是 .33 逐文件/逐行复原原 RealHS 锚点，不改原包，不需新 mask，不改其他阶段。

## 历史排重

- [SAM-G1 强度](../../docs/evidence/full-production-20261213/sam-h600-strength.json) 在相同代理但**没有 Agree20/HS**的纯几何回放中，.33 比 S0 +.0590/+.1528 pp，.66 −.3438/−.3672，完整 S2 −1.0040/−.9893；前两者区间跨零。SAM mask 全替换表现更差，不能把掩码几何原样等同 GT 框。
- [旧 P13-swap3 线上剂量](../../docs/evidence/full-production-20261213/sam-dose-online.json) .25/ .33/ .50/ .66 显示 60.9/61.0/61.0/60.8%，不是 IRX RealHS；[RPSB60x2+Agree20](../../docs/evidence/history-reuse-20261213/rpsb-sam50-agree20-online.json) .50 显示 61.1、.33 为 61.2%，同一个 RPSB 母体同剂对照，但不普遍外推。
- [N1/N2/N3](../../docs/MMD_Kiro_round9b_validation_20261213.md) 轴向/形状分配和多视图中位数都未赢同几何/同分对照，提示或图像之间一致也不是 AP 成立的充分条件；[SAM23 非等权](../../docs/evidence/sam23-asymmetric-20261214/README.md)逐边 Oracle +.3354/+.3619 pp，实学选择器连同 HS −.0217/−.0024 pp。保持单源、不加自适应门、只核一低一高。
- 仅找到有完整标签、提示身份和 Agree20/HG1 回执的 RGB ECDet 成熟 P13E2/P2E2。已有 IRX-R12 H600 同槽原生 S0 与 IRX-K 候选不等于具有同提示 SAM cache。不得把 RealHS 原生产 NPZ 按相似框/文件名移给有标签代理。

## 准备状态

[冻结协议](PROTOCOL.md) · [CPU 入口](replay.py) · [受护服务入口](run.sh)。`.27/.39` 冻结点 `9239b72547d892a212405f1acf18d9da5c777ee1`。TX 已部署源码，编译语法已核，首个等待服务只消耗 0.0085 CPU 秒，尚未获得锁、未读评估标签、未跑任何臂，已为保持 H2 → 1280 → SAM 顺序撤下等待。另有服务顺序确认后才允许启动。正式结果应在独立结果 JSON 记录；缺失报告不是 STOP 科研裁决。
