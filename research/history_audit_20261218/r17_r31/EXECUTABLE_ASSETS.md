# 历史复审可执行资产与 R19-LF 资源申请

截至 12‑18 23:20 左右（北京时间），下列新增评分均未启动。拒绝把资源等待、工程资产缺口和负收益混为一谈；只使用既有 H600 范围，不读 Test1000，不改 GPU 队列。

| 资产 | 真判据、已有证据与下一动作 |
|---|---|
| **R18 Cascade E26** | 原 .50 NMS fusion bank SHA `a76a587e4835723a5b49b527ba65d09e676bdbe2cb70a29da2fcf007d2724485` 实际重算通过；原 V10 W2 追加 −.46903 pp（已评分）。现代 P13E2 S0 仅 W2 追加，入池不再做成员 NMS（已授权，未评）；e27 是可恢复完整状态，非本次候选。 |
| **R18 C2-A E10** | 600 图 raw SHA `64e5dfe36e7824c289677b343165ca652dbd1bf6acd4e7ebaadecd9d7a01094f` 已重算；旧 V10 替换 −.48454 / W2 追加 +.00537 pp（已评分）。现代同一 P13E2 S0 原生一次 NMS70 后仅独立 W2 追加；不改变现有 Best87+四窗槽，不并加。原 E10 有 H600 选点历史，不冒充盲测。两条共 CPU≤6核分钟/墙≤9分钟/RAM≤5GiB（实际 cgroup 3GiB）/新增≤100MiB/GPU0/swap0，前32图再用；计划逐图复现同一REF。 |
| **R28 XBest93** | TX H600 RGB1024/FP32 raw/top300/600图 SHA `31945d1b26f3cf13d79ee4e107f934a414935c71bfddd854761dbdb42aadfee3`，E93报告及当前 P13 的 XFinal SHA `130487c7593187563636cb9f7ebc6505fad82c10c9a620e40c8d42c2631e57b3` 均已全字节验证。**只同槽 XFinal×4→XBest93×4**，一次同口径 NMS70、原25路/42.5总权重与 RealCredit 不变、600图复现REF。旧R32折头历史 Best 59.383146 vs Final 59.432479 不是当前池；有H600选轮偏差。已授权CPU≤8核分钟，保守墙≤12分钟、cgroup3GiB（≤5）、盘100MiB、GPU0/swap0；等 R47 真实终态后。 |
| **主 R19 P3** | 真原服务器资产识别出 `route2-iro-s2-ir-b8-w4` / `route2-e1s2-rgb-b8-w4`，原 `runs/route2_f1/candidates/<run>.json.gz` + sidecar 或原 `runs/rgbdt/<run>/weights/best.pt`。队友分支仅有汇总及原执行脚本，TX 本次查授权迁移/研究/训练目录未找到这两个逐候选银行/权重。旧同数对照在V07代理有信号；无完整冻结资产，不立可运行，不拿R6/R7混模态作替身。 |
| **主 R42 家族预算** | [原已结案](https://github.com/luqie0106/multimodal-object-detection/blob/fdb473301198d9e205d472fee64a493befe9e2ab/docs/MMD_R42_C3_family_budget.md)：旧X/Full/C3 current 4/4/4，A4/4/2，B2/4/2，C3/4/3，noC3 4/4/0，oldX6 6/4/0；另去掉Full，一共8个新AP+4个真实600图基线复验，exit0。历史留出 A/B/C +.0653/−.1166/−.0377pp；含Full强化读数有训练重叠。预算改变关联/加权/分数/RealCredit，不等价于新 W-LT/FamilyCap/P2 Medoid；不重复旧矩阵。 |
| **R26-B / Kiro R18 E1** | R26-B 真实内部学习器按冻结规则全部恒等且内部门失败；H600只生成Identity，没有 B 学习器成绩；开启门控须新的证据，不是免费缓存补评。E1从未训练：原 F_A 冻结同query和memory上的带符号残差分支 D×2/D-M/D-P/D-S、真标签匹配与双池 S0/HS 迁移仍无；原估计约1.1 GPU小时/CPU20分钟，C‑3R 质量/后来的LF不是该任务。不执行。 |

## Kiro 原 R19-LF：重新研究可做，但不存在原样恢复

**阶段 A/B 的候选素材完整。** A/B700 各自原始预测、原 COCO标注与场景割（318/290，组不跨臂）、原 Train1400 清单、原 H600 两模型 raw 与旧环境版本均核对。双池 B 核到实际 **原 V38 dual22 [R45 2+2] / dual44 [R45 4+4] + RGB ECDet×2**；旧 REF 全字节 SHA `bad2f3f74ac570b9d6f6c877d829e68394c411389bfee2fd4b675db6db89e52a` / `fc88e8a49c6ce3b41ea725a8a453f8d423f84f816babfd763a6b53c12d7986b1`。ECDet raw `ce201580…9dc0`、F_A H600 与两个原 REF、五份头、23/23初始成员/尺寸资产、两路R45预处理、原manifest/recipe/e0/scorer/truth/folds 均实际匹配。NMS后逐行与双池真实输出仍需正式进程合约验证，不能用现代同名 IRX 基线代替。原冻结 L5/INS/PERM 与逐行 mask 确实没有在原任务落盘。

- **A（获批，未启动）：CPU≤3核分钟/墙≤5分钟/RAM≤4GiB/新增64MiB/GPU0/swap0。** 原 `prepare/heads` 仅在B700拟合L5/PERM/SCORE、A700拟合INS；原两层 seed31（HGB与类别×面积三分层置乱）与单线程环境；头只按一次拟合。原 H600 仅复核汇总，不入训练。持久化4个头、155,373行严格原顺序身份/原分/预测值/掩码，EC-H 75,710合格、每臂降分71,551；记录两域 AUC、原TP和剂量差。初始逐行旧模型未保存，所以只保证原合同与输出身份可核，不承诺原模型的逐位复刻；不把微小浮点差异作独立否决。旧AUC+.020门与 −4pp 代表性原样记录，不是这次诊断晋级条件。
- **B（获批、A与基线资格后）：CPU≤18核分钟/墙≤25分钟/RAM≤5GiB/独立盘≤192MiB/GPU0/swap0。** 只读 A ledger 和原历史两池，核原 EC-H 行等值、剂量和高分掩码；不加载/重新拟合头。每池 REF + L5/NATIVE/PERM/INS；同原 .1 乘数/.001 截止，不重NMS，原 scorer 600 scene draws/364组、五折、新/共享、逐类、去最大两类和旧 O5 捕获比。首32图检查两池原REF逐框和预算，变体前32保留复用；按原真值辅助O5只比历史，不重跑或生产。若进入评分时原REF／行关联无法证实，分池标 BLOCKED，不使用现代替身。Kiro 原门只作 B 的结果解释，无论实际 AP 不自动 LF-E1。
- **状态**：Mac 无原环境及原 A/B候选/标注，不能拿 Mac 替身提前跑。TX 三个工作包已封存；最近无启动，绑定原共享 sidecar/重放锁和高优先顺位。读数当时 CPU PSI some 9.0%，超过4%保护；完成 Swin-B承诺后可用余量不足原3GiB门，各包未预约、未运行。预留预算不是实际用量。

独立 TX 只读交接目录：`runs/research/r18-mature-endpoints-20261218a`（部署SHA `efb6119f…72`）、`runs/research/r19-lf-g1-restoration-20261218a`（`8791585c…19`）、`runs/research/r28-best93-modern-p13-20261218a`（`1d46dab1…2c`）。正式回执随后按各阶段 `{complete,terminal}.json` 与原共享锁释放核收。
