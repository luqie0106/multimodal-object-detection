# KD-e10 同槽比赛包：HS 旁路

仅一次固定授权。输入是已结束且退出码为 0 的生产目录 runs/production/kd-e10-production-20261213，复用 P13-swap3-KD10x2 的融合 S0、同池 base 几何缓存及 P13-swap3-KD10x2-SAM33-Agree20 成包。RGB60×2 同槽换成 KD-e10 EMA×2（累计 7,000 更新），不再增改成员、权重、门控或分数，不叠加 SW1。历史科研裁决不改，线上成绩仅作比赛反馈。没有额外前向、训练或标签读取。

- 原版 HG1：LouisLu010/multimodal-object-detection@cda16af1a8ad5303604d8e600bb62c87a5d12373，复用天选 runs/production/kiro-hg1-20261213a 下已验证源码及既有 SAM-G1 接口；主仓库检查基线 94335969cfdf28028fc76c78ef8f6eab3b3e428b。脚本从新目录调用原始 H.cmd_produce，assemble 的观测器只核对返回内容，不更改结果。
- 对每个 SAM33 几何主框，取其同一提示的有效原始 SAM 框；IoU ∈ [0.50, 0.995) 时生成同类备选，分数为 0.03 × 该主框 Agree20 分数。主框在前、按分数稳定降序取每图 Top100。用同池证据核验 SAM33 主框与输入 ZIP 类别、坐标一一匹配；原始主框保留行在每张图内均与基包对应前缀逐字节一致。
- 在天选独立目录 runs/production/kd-e10-hs-20261213 下运行 run.sh；上游训练、推理、融合、SAM 的时间不计入该 CPU 旁路。上游 ZIP、S0 与两份 manifest 的 SHA 以及 1,000 个 npz 和 agree.npy 按 S0 顺序组成的缓存摘要详见 HS.json。
- 复用既有规则解释；格式/CRC 通过不等同于主办方另行确认多假设解释。未代提交。保留原 HS 61.6%（ddd8b273…）、SW1_HS 61.6% 和其他回退包。
- 99,952 个基准主框，94,479 个有效备选；5,437 个备选进入 990 图的 Top100，挤出 986 图中 5,389 个主框，保留 94,563 个原主框，共 100,000 行。入围数不是净增 TP 或榜分收益。SHA-256 为 5c11a56de213b622216a3f06766f7eef89d5a4f617fe769b3452348131a05c11。
- 2026-12-13 19:57:11–19:57:19（UTC+8）天选单线程 CPU 旁路完成，exit 0；服务墙钟 7.623s，CPU 7.614s，进程峰值 RSS 220884 KiB，Swap 0，GPU 0。
- Mac 已同步并独立核对 SHA-256、CRC、1,000 份 TXT 和 100,000 行；位置 ~/Documents/mmd/runs/production/kd-e10-hs-20261213/delivery/P13-swap3-KD10x2-SAM33-Agree20-HS/results.zip。
