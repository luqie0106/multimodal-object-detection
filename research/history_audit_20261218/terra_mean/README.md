# 冻结：R16 Terra 固定种子均值迁移

授权 Sentinel_9ebaa5b415c0819195703a5d05da11b8。只做现有 Clean1400-25、Mixed25 两池各 REF→Terra 一次，H600探索复用域；不声明独立确认。零GPU、训练、拟合、生产及Test1000。硬限CPU累计600核秒、服务墙720秒、RAM3GiB、盘0.15GiB、无swap、单物理核/单数值线程、nice19/idle IO。合成准备保守扣5核/墙秒。OWL→P2E2→R18真终态及释放先行，接原CPU sidecar、现有 replay-heavy 锁、原压力门；不动主FIFO，不套用旧B特批压力分支。

## 冻结算法及准入

实际原始入口重放两池各600图REF，逐图坐标、类、分数、席位和顺序精确等于原封存。新臂只换原 fusion：同类按 w×score 稳定降序取首未占候选作为固定seed，将严格IoU>.75的未占候选一次归属，原Terra的NumPy加权均值及avg/no-overflow分数，以当前真实来源数、实际权重和归一。原 native C4/Best 旁路、前200、固定RealCredit、NMS90和Top100不动。旧V09原实验最终输出Top100；新臂不会多加一道信用前截断。仅MEAN，无SEED。

首32图含两池真REF与新臂，实际预算区，不重复，先无标签外推，资源不足或对齐错立即停，不少臂、不换近似。整批预测封印才加载GT。评分器正式12类mAP50–95为主，场景配对300轮、五折、shared/novel、各阈值救回/损伤仅作归因，输出资源实耗。

R16现有正结果是旧S11低分异构尾补 .03/.98，已经现代复评，非本项。旧Astra complete-link／源互斥，P2 MEDOID、Hybrid X机制亦不同。只将固定seed归属循环用无fastmath的Numba实现；在真实CPU环境的12组合成25路上逐值与原Terra一致，墙1.30秒/CPU0.92秒、峰值173,388KiB。先前临时工作路径的导入失败不足.1秒已整体扣账。无真实H600预跑，不占其他阶段的重放资源。

## 独立资产补核

|机制|资产和固定原件|状态|优先级／余量成本|
|---|---|---|---|
|R4-A B，固定类别/坐标/100席的等权质量混分|E81/61场景，Q岭alpha=.01、9列；Mac runs/val/mmd-r4a-fold0-screen/{fit_parameters,comparison,integrity}.json，候选SHA 1ca05a950e7e…|已测弱正+.0764[−.3541,+.3239]；旧+.50门淘汰，不是负或已现代复验；不像 R22-R/B1-T 的数据、特征、监督或介入点。|低；需要确证成熟接口同义；若仅固定头CPU5–10核分估计，未经授权且不推荐。|
|R4-A C；D及Fold1|同原件；C保留旧分、最多两原备选坐标和预测正增益门|C真实−.0901、AP75−.4034，后者区间[−.7900,−.1016]；D及Fold1未跑。|不复投旧C，不伪造D/Fold1结论。|
|R11-C 纯IR-only YOLO11s|主线 mmd_r11_ir.json、R11全局台账；8-bit RGB编码IR原字节、COCO YOLO11s 85a76f…、Train1400 RGB IR-only 1024×60轮|已实现未测；TX六个R11作业皆没有IR终态，三次80失败及两个成功只是DEIM setup/finalize/COCO准备。R5 RGB+IR、BT1 RGBDT、IRX Real/Zero均非等价。|低；必须新训练；旧同硬件60轮1.0–1.54 GPU小时只作参照，不新派。|
|R31无头 Cross|R31 Codex/Astra报告、MMD_R31_R32_final_report；旧V12同R6/R7×.5固定对照58.915378 vs 58.550737，未提交无头；原生库见r32-cross cache|历史正+.364641；查未见现代真同母体/旁路/前选席的全链去信用。R26 S4 仅末端固定席位，R44/V38换头/候选，不等价。|低成本需另批：现代LB同28路同前200、Best/C4和NMS90/Top100，仅原输入分关RealCredit前选席作用，先确证真REF；H600 GPU0、CPU≤12、墙15、RAM3、盘.20估计。生产另报SAM miss GPU≤10／CPU≤28／墙32量级，保持真实SAM33/Agree20/HS；非授权，未启动。|
