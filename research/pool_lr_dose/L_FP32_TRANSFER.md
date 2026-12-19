# L E6 推理精度收益为何没传到成熟池：可复用冷准备

本项**只完成冷准备和读取既有正式回执**。未重放、未新评分、未打开 GT/H600候选体、未新跑GPU。保持L-R以及其他已批任务，不另造融合框架。

## 已证实的数值

同一 E6 checkpoint 6df1872d992d8e647f1d124ba408d2cdd7c09d65110f301afbbc673c39364482，同次前向600张，原生全部逐图逐行与旧产物一致。FULL 不是 backbone/decoder FP32 重训甚至不是全网络 FP32 推理：900 query 的 BF16 outer regression delta 转 FP32，加真实FP32参考的 inverse sigmoid 后无损传入原解码入口，logits/骨干仍原 BF16。原生类相关 Soft-NMS 可因坐标变化而变排名及留存，FULL 不等价于固定席位纯换框。既有封存 bank SHA 1c5ef9c156c7dfece7247d63b826276967b7bd9fc9b0ed2384f3a9100142525e。

|既有正式口径|原生 mAP50–95|FULL mAP50–95|增量 pp|AP75/90/95增量 pp|
|---|---:|---:|---:|---:|
|H600 L单模原生解码|31.628806|34.419134|+2.790328|+3.1135/+3.5412/+1.6624|
|P2E2成熟原LB S0|60.534129|60.547518|+.013389，95%区间[−.056779,+.069791]|−.021612/−.066955/+.028637|
|P13E2成熟原LB S0|60.523736|60.483949|−.039787，95%区间[−.125401,+.026386]|−.099990/−.042982/+.036232|

全池精确匹配账本里，P2 AP90/AP95 FULL净新增/损伤分别13/22和8/10；P13 11/18和8/9。计数不决定 AP 包络；原生精度增益对 S0 没有稳定兑现**已成立**，WBF 是不是主因**未知**。既有 P0 几何固定席的 L/B 投票干预不是本次 FULL soft-NMS 对照，不拿 P0 充当本题结论。原线上排序未实验。

## 唯一建议的后续只读归因（未执行，须另批）

只重放两个已封存 native/FULL 端点，各用同一 P2E2/P13E2+L+B 配方，4×600场景；除 L 外所有入流、25路原成员与B、WBF .75/权重2、原折 RealCredit、原 NMS90/Top100/破同分不改变。不再评分 OFFSET/ATSS/ROI，不运行“额外L票”或再拟合。B-only 两池旧 sealed predictions 作为不含L但保留B的同构可覆盖引用，**不需新增完整25+B replay**；旧四臂完整封存通过的哈希与各block实际路径先核。若旧B-only最终席位未保留，不能把有/无B或旧REF错名为同构；只读原不含L的原生候选边界作为覆盖上层读数，并注明没有最终容量对照，或必要时停报，不暗加一次全池跑。

1. 先验签原候选、B-only/LB旧输出、FULL已封block、原池配置、历史 E05/折/环境。前32无标签，计入总量，逐图逐字段原生/FULL最终S0等于历史所有可用目标，且 anchor 与 native/source scope 一致；任一失败不进GT阶段。复用原 source/score.py 的 px_rows 和 core.nms 进行 .001 + 合法坐标输入和 native NMS70；本目录 flat_ingress.py 仅将真保存 raw_query_flat_ids 与 retained_query_flat_ids 按顺序拼回相同原生输出，验证 query<900、flat%12=类别，并保持原 box 对象身份，**不以坐标或 rank 猜对应**。若原 NMS 返回对象拷贝，停报或在原函数真实同步记录 index，不用排名字典救。原始 pre-SoftNMS 未留盒坐标，故该早期只能读 raw→retained ID（掉留事实），不能还原其匹配/几何损失。
2. 复用原成熟 replay 的 compose、原 WBF trace/P0手法；只在同一次原调用旁路登记输入行来源（L原 flat，B真 query×class，其他 immutable route＋原输入行序）、原 cluster 成员、pre200 截断、C4/Best旁路、原 credit 及被 NMS90/Top100 丢弃身份。重放或改装 tracing 前后以原点位完全相等为硬门，原 numpy argsort tie和所有实现不动；如果 WBF exact重复浮点行无法唯一追踪，单独标歧义，不按坐标重接或换稳定策略。原 pool 已有对比窗口到 S0；没有 SAM/Agree20/HS，不新加入，不能推全链。
3. 席位账本、权限下标签只在签好的 lineage 上离线做配对，同原 E05正规匹配：a) B-only已覆盖 vs L 新命中；b) 单 L行解码或入流丢失；c) 簇成员改组或 WBF/pre200 消失；d) 成员完全相同但成簇框 IoU 增益小于真 L 坐标的增益；e) 仍有高精度候选却因任何真实 score/NMS/Top100 阶段未传出。保留每一层多解与未匹配，按GT同类覆盖 vs 正式1:1，三类阈值 .75/.90/.95（.50作为覆盖诊断），宏/类别、是否多个票及方向。分数也变时，同成员坐标混合中的 a_i=weight_i·p_i 变动可由原归一化一次计算固定其他原行和原置信度的几何读数，但只诊断固定成员的直接项，不能充当全量因果干预。记录哪些高IoU真增益在旧B池已经覆盖，分别报告救回/损坏，不把诊断事件加总成 AP。
4. **仅当**未覆盖的独有救回确实大量存于该坐标、在固定同成员时消失，且不是 raw/associate/credit/容量优先，才提出一个另批的只改 WBF geometry 的原生 L 坐标旁路，保持原投票、类别、原 score、固定容量及非L席位；不用GT决定旁路，不无条件加 L，正式 AP 同阶段检验。若主要损失由已覆盖或排序/容量导致，不推荐这条。

资源提案 GPU0，CPU **18核分钟硬上限**，wall25分钟，RAM4GiB，磁盘0.45GiB，单物理/单线程、swap0、nice19/idleIO、现有守护/replay-heavy锁，H2/ECDet/L-R有绝对资源优先。实测原8个成熟臂+5 standalone+统计，663.49核秒、2.34GiB峰；本次4个成熟条件约332核秒量级，预留追踪、匹配和120%估算裕量。首32根据实际时间/I/O推算；超预算即归档未完成，不缩样或继续 GPU。可只保存选中条件的稀疏 stage账本及抽样代码，原完整候选 stay local。预备工具仅以无遮蔽CPU合成夹具验证身份，不代表已上真实入口；实际 bridge/32 admission 与任何归因试验都还未开。

已验读路径：原始成熟 LB 的 e6_mature_replay.py 与 lb_frozen_mature_replay.py；precision-r1 的 source/{common,gpu,score}.py、score-result.json、source seal；WBF P0 complete。既有独立 CPU评分的资源来自 score-result.json cgroup.total，GPU是当时原独立封存，不计本轮消耗。
