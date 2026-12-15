# B1-T｜强池存在性信用迁移，独立送审稿（未执行）

**建议只审这一条：在 P13E2 原席位上检验可迁移的 B1 机制。** 默认停止，须另批全 B700 一次拟合、H600 同父框请求提取及一次封闭评分。本轮只审源码和既有回执；没有访问原始候选或标签、运行拟合/评分、启动 GPU 或制作提交包。不是改写 [B1 原协议](PROTOCOL.md) 或重跑原实验。上游 main `f6289452a72cd1396afdca45afb356f7be72dc63`。

## 为什么需要新桥接

- [B1](B1_RESULT.md) 的 +0.354457 pp 是相对原 R22-R；相对去 h / 直接 Y 的 +.111914 / +.133714 均跨零，去掉最大两类后相对直接头为 −.139363 pp。十档命中 GT 集合没变。优先检验 **已含强信用头的名单能否再改善排名**，而非重复证明弱池存在性。
- [H1](https://github.com/luqie0106/multimodal-object-detection/blob/adaae589bba3fa5e8340bdb7a2a5351f8530cd38/research/r22_kiro/h1/RESULT.md) 同三族 +.700813 到 [H2](https://github.com/luqie0106/multimodal-object-detection/blob/a9bd8edddbdc98404752aa3ff804fdfcc8e4ba6b/research/r22_kiro/h2/RESULT.md) 成熟三族 +.218296 且跨零。[H3](https://github.com/luqie0106/multimodal-object-detection/blob/2beed001400ae1dc727f8642da54aa8626f23aef/research/r22_kiro/h3_screen/RESULT.md) 准确投影只覆盖 21,088 / 59,968 主框，含 SAM/HS 的并行 +.044242、替换 −.307530 pp。不能把三族影子行当强池父框，也不能把历史数值直接作本试验对照。
- 原 B1 没有一个可部署的全 B 训练头；留折概率不是模型。三族簇身份/分歧、D 成员 FDR、分值和绝对排名依赖具体簇及比分口径。25 流含原生补框，无法等价填充。故本次是**接口约简后的机制迁移**，不是原 329 列头逐位外推；失败也不能分离丢列、域偏移或强池饱和。

## 冻结建议：一个域，一次评分

1. **源域一次训练，先于读取 H。** [B0.py](B0.py) 和 [B0 回执](evidence/B0.json)：天选 `~/projects/mmd/runs/research/` 下 `r25-a-20261215/B0_oof.npz` 的 X、E、Y 与 `r24-a-20261215/{parents,requests}.npz` 的 h 通过历史文件 SHA、stem、原行号、类、归一化 cxcywh、图尺寸和行序对账。70,000 行只取 X[:,25:49] 为 V（24 列），X[:,25:73] 为 T（48 列），T+h 为 Th（304 列，h FP32 256 维）；不使用旧 OOF 概率作训练列，亦不重算 B OOF。E 是同图同类最大 IoU≥.30，不消耗真值；Y 为原 W0 排序十阈值贪心 TP 均值。不得改变固定监督。以全 B 拟合下表所需 5 个小头各一次；锁定模型、配置和列顺序 SHA，重载后才处理 H。无早停、不加权、不扫参。复用 [B1.py](B1.py) HGB：E 二分类 log_loss，Q 和 Y 平方损失回归，步长 .08，最多 15 叶，叶≥100，L2=1，seed 31。锁后不重训。
2. **唯一目标域。** 原 Train1400 P13E2，25 流、原五折 RealCredit 和固定 NMS90 / Top100，SAM 之前。用 [A0 REF](evidence/A0.json) 的 source_ref `fc88e8a4…` 和 [K1 b.py:reference](https://github.com/luqie0106/multimodal-object-detection/blob/0ecce69aa406fd46f9c8831a08e1f2bd1d3be0e9/research/r24_b/b.py) 的 `r24-b-k1-20261215/traces.pkl`，每图取 trace[0][:100] 的 (原终席 b, 信用前分 s)，逐行对账。原 59,968 行不补齐、不丢失，含原生补框；固定席位、框、类别、原破同分顺序。逐行还原 c=b.confidence²/s，应在原 [.001,1] 范围内（只容舍入），无效、缺失或关联不明停报。保留 REF 原浮点值。此处 s 是该席位的实际前信用分，不擅用另一个池的 WBF 分。历史五折信用已含 H 域既有 OOF 信息；本次既不重拟合也不把 H 称为全新盲测。
3. **同批真实父框、同尺度特征。** V 使用 [原 rank.support](https://github.com/luqie0106/multimodal-object-detection/blob/2beed001400ae1dc727f8642da54aa8626f23aef/research/r22_kiro/rank.py#L8-L25)，F_A/R_A/D_A 三个 A700 固定端点，H 端只复用 [H1 原三路](https://github.com/luqie0106/multimodal-object-detection/blob/adaae589bba3fa5e8340bdb7a2a5351f8530cd38/research/r22_kiro/h1/evidence/result.json) 的 H.paths，不调成熟替身。原始 ≥.001、同类 NMS .70；对每图**原 REF 顺序**算 .50/.75/.90/.95 同类 IoU×原分最大及依次消耗的未用见证，每源 8 列。无支持才为 0；缺某源停，不以 0 填补。T 追加父类 one-hot 12、父框 p、原始请求框 q、q−p 各 4。B 原序是 W0，H 原序是已信用排序的 REF，见证消耗的条件分布可能变化；不按改分后顺序迭代。
4. **仅新增一次 H 请求。** [R24 capture](https://github.com/luqie0106/multimodal-object-detection/blob/15d06dcbac5987a565ca458df70e59d40fd696bc/research/r24_a/capture.py) 的 F_A 17,500 步 EMA `4d6a2478…`、1024 RGB、b1、FP32、类别嵌入与 inverse_sigmoid(p)，冻结 eval。每图按真实行数 m≤100，一次原前向及原 memory 上的 m+300 混合解码，普通行看不到请求，请求只看自己与普通行。绑定 (stem, 原席序、类、原框、原分、尺寸)；保存 offsets、q=raw_cxcywh、末层 h 和父清单摘要。不得复用 B 的 h、C0 的空间种子、普通 native query 或近邻框。首 8 图核原生后缀框/概率，前两图首请求单发对批量（沿原 1e−5 口径），核隐状态来源及有限值。不同精度禁按名次接行。原 quality.loader('H') 会读 GT；改用图像清单、原变换及尺寸的无标签入口，不能直接调用该带 GT 包装。只有评分进程在锁定各臂后读标签。
5. **同席同分接口。** 冻结 REF 不变。其余统一 `sqrt(s × (c + clip(u,.001,1))/2)`，沿用 H3 等权并行原始信用，不二次乘已改分数。不另做纯替换、比例扫描或任何二次筛框、NMS、SAM、Agree20、HS。全行一视同仁；这不验证重新选席效应。

|用途|u|拟合|
|---|---|---|
|主 M|E(Th) × Q(T)|40+40 树；Q 只在 B 的 E=1 行学 Y，推理用于全部行|
|无 h N|E(T) × 同一个 Q(T)|40+共享 40 树，同批请求坐标仍在|
|直接 D|Y(Th)|80 树，等总树数，不保证有效容量相同|
|见证 V-only|Y(V)|80 树，可迁移支持列的直接基线，**不是**原 49 列 R22|

## 预登记判读

- 主差为 M−REF。按 E05 原图序、稳定排序、逐图逐类逐阈一对一重配，严格 recall 的 AP101。REF 复现 mAP12 **60.360189%**，固定去 ball 和 tricycle 的 mAP10 **60.649484%**。同 364 场景配对重抽 600 次 seed 20261207，按重数重算完整 AP。报告各臂 mAP12/10、AP50:5:95、逐类、原五折及差值区间，TP 新得/失去/换领、改分覆盖、前十和无 F 行、去最大两类敏感性。229/226/145 的 A 共享/B 共享/新场景及特征分布偏移仅作解释，不能用于拣选。B 训练、H 历史开发与共享场景偏差不在条件区间内。
- **只允许 M 作为候选。** 沿用原强池 S 的量级与保守区间：相对 REF ΔmAP12 ≥+.10 pp、双侧 97.5% 配对下端 >0、ΔmAP10 >0、ΔAP50 ≥0；且 M 对 N、D、V-only 三个 mAP12 点差均须 >0。全部按未舍入值；区间跨零但点值够记未决并停，其他不达记未过并停，缺资产/身份错配为工程阻断，不挑其它臂补救。这里只是一次单主臂送审门，不声称控制全项目重复检验。
- 机制独立判读：M−N 才是新增 h 的条件增量，M−D 比较具体拆分与直接学习，不是纯网络结构因果。两差另报 95% 与各自 97.5% 配对区间；只有对应 97.5% 下端 >0 才报告该项有正证据。仅胜 V-only 不足以证明 h；主门与机制门不互救。若匹配集不变，只能称重排。任何结果均停，不启动 B 的其它域、生产或训练。

## 成本与授权

- 依据：[B0/B1](RESULT.md) 两阶段五折各约 52 核秒；[H1](https://github.com/luqie0106/multimodal-object-detection/blob/adaae589bba3fa5e8340bdb7a2a5351f8530cd38/research/r22_kiro/h1/RESULT.md) 全流程约 53 核秒；[Q-B](https://github.com/luqie0106/multimodal-object-detection/blob/15d06dcbac5987a565ca458df70e59d40fd696bc/research/r24_a/RESULT.md) 700 图服务 161.23 秒 / 195.86 核秒，reserved 642 MiB，主存约 3.75 GiB。等速 600 图约 138 秒，不是实测。优先按历史 SHA 确认必要资产在位，再拟合、提取、评分；不允许另补三族前向。
- 天选名义 → **含 20% 余量的申请上限**：全 B 建头、H 输入整理和评分 4→4.8 核分，捕获主机 4→4.8 核分，**合计 8→9.6 核分**；GPU 持锁 3→**3.6 分**，累计服务墙钟 7→**8.4 分**，主存 5→**6 GiB**，reserved 1→**1.2 GiB**，工程 2→2.4 人时，10→12k Token。单核数值库，GPU 阶段最多 2 主机线程，低优先级无 swap、既有共享锁。失败尝试计费；首 32 图外推越界即停，保留可用缓存。以上是待审预算，**当前执行消耗为零**，未查天选实时状态或重验资产在位。只提交此稿，不含任何执行授权。
