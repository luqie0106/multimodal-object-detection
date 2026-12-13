# HR45Final｜一份独立对冲生产包，2026-12-13

锚点是原 61.2% 的 P13-swap3 + SAM33 + Agree20（d05dc4d4adef…），不是 HS。唯一新增几何来源为旧 R45 LT-DETR Large Final72 原生 EMA，Train1400 第 6300 步。历史 Test1000 原始 Final 导出与本次 H600 研究使用同一权重 SHA 348aa4ad93ef…、RGB 1024×1024 FP32、300×12 无预截断、原图归一化 cxcywh。未选 Best、翻转视图或 Full 权重。member.json 记录历史原生缓存 6d7fa7b84a19…、筛后缓存 5e5f0c8c4ed9… 及源回执。

沿用 followup 的 ≥.001、分类 NMS .70、Top100。Kiro 入口 HE 是“指定单成员”的内部实现名，本次实际传入仅 R45 Final，没有 ECDet 或 SAM 的额外备选。主框按原分数顺序各取同类最大 IoU 候选，不重复使用，IoU ∈ [.50,.995)，备选分数 = .03 × 主框分数，主框在前稳定排序取每图前 100。SAM33 仅作既有锚点，不改变门控、置信度或主框几何。

99,978 个主框，构造 37,984 个备选，最终 5,232 个进入、挤出 5,210 个主框，留下 94,768 行原文逐字节一致。Mac 复核 SHA 和 CRC，1,000 个独立 TXT 各 100 行。仅缓存离线生产，未读标签、未训练、未扫描、未提交比赛，没有改动既有资产。格式通过不等于主办方已明确允许同目标多定位假设。榜分反馈仅属比赛生产，不算独立科研结论。

复现：tx 主仓新目录放 member.py、production.py、run.sh，复制 runs/production/kiro-hg1-20261213a/research 至同层，执行 bash /绝对路径/run.sh。原始缓存留本地。双步骤 exit 0，CPU 单线程，服务墙钟 39.739 秒，峰值 RSS 1,465,724 KiB，GPU 0。成员及生产 JSON 内计时为脚本内核耗时，不含完整解释器启停，服务总耗时见 receipt.json。
