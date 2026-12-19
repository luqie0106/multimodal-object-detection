# 427da40 冻结排序与集合归因：独立 CPU 实现

授权 `Sentinel_dba51491bce8819195aa2a487dfdc312`；当前 GPU 训练绝对优先 `Sentinel_f05f5cc9155c8191aab21eb43a5ecde7`。参照 [复审报告 427da40](https://github.com/luqie0106/multimodal-object-detection/blob/427da405776f422c1013e39a2acde05d00775566/docs/MMD_fusion_ranking_visual_review_20261219.md)、[原成熟执行与资产摘要 14e1e07](https://github.com/luqie0106/multimodal-object-detection/blob/14e1e07748f937439eedd3324ab342173223e7ab/research/mature_replay/RESOURCES.md)、[旧评分协议](https://github.com/luqie0106/multimodal-object-detection/blob/14e1e07748f937439eedd3324ab342173223e7ab/research/mature_replay/rank-hx/PROTOCOL.md)。H600 同 600 图/364 场景，固定两份成熟 25 流 pre-SAM S0，不迁移母体、不把两池当独立重复。GPU0、无人自动提交、不读 Test1000、不拟合、不加臂、不进生产。

## A-raw：唯一三个新增输出/池

现有 `*-rank.pkl` 的已知 SHA 精确绑定两端真池。REF 用历史真实 S0 gzip，REF 与 A-raw FULL AP/匹配各用原 NPZ，不再次正式匹配。P13 REF 用原 `compression-20261217a/adaptation/p13/ledger-ap.npz` 的 `ref,ref_ap`，及 `result-ap.json` 的原 `ref_class`。两份旧分的新增/损失与各档 AP 都重新绑定到同一冻结场景顺序；145/455 若缺缓存仅用已经存在的 winner + 正式 AP 算子取两组，不重新跑旧候选匹配。重复近邻误报独立描述，不替代正式 AP。

- 统一真实图/类/逐位 float64 xywh 身份，无一对多 (`cluster/score/rank` 不当 ID)。所有新臂复用所有席位，保持原同分行键，在评分入口只做稳定排序，不再执行 NMS、cutoff、Top100 选择或改变浮点精度。
- CROSS 对 REF 的局部顺序赋予 FULL 图×类别分数多重集合；SHUFFLE 同池/类/同类数量/REF最高分十分位按 stem 循环将整组 CROSS 分量移一位。十分位只用该池各类别现有 REF 最高分经验线性分位 (0.1…0.9)，等于边界取同一右侧档；有同值浓度时保留空档，不为了平衡人为拆并列。单例保持。CROSS 与 SHUFFLE 对 REF 正式一对一匹配需十档逐真 GT 且逐原几何身份完全相等，即使不同类重新交错使每图行号变化，亦不比较未经映射的新名次。
- LOCAL 给 FULL 的图内同类顺序赋予 REF 分数多重集合；因 REF 相等分出现不可控换序时，把未兑现换序记风险，而不是新造分数/tie-break。LOCAL 仍会改变跨图某框排名，四读数非可加。
- 比较固定为 CROSS−REF、LOCAL−REF、FULL−REF、CROSS−SHUFFLE、FULL−CROSS，两池同时用原成熟 E05 全十档和固定 paired 场景/五折及 145/455。标签只在两池派生名单真实封存后读取。3×2 新 AP，不需重定位/拟合或调用五折残差头。

## W-only：真正完整四格不被现有封存识别，只保精确末端支持

原 `rank-hx/stage.py::judge/shortlist` 只封存 C4/Best、W-only/HX 完整处理后的最终预测（`*-HX.pkl` 中取 W-only）、评分 NPZ 与逐池阶段汇总。真实 TX 目录清单无两路径完整未入席候选身份、同一候选在两路径的预信用分/消费上下文/信用分或 NMS竞争行。不能用 exact 几何相等也无法推论同一个 WBF/sidecar 来源，更不能拿近邻代替。这批不做四格、不重建全链、不运行定价器/聚簇/模型，不花满 25 核分钟。W-only 强制复验旧最终几何等值支持数（P2/P13共享54,921/54,955，旧独占5,029/5,014，新独占5,015/5,007），拆原正式逐 GT×阈值救回/损伤的末端共同和独占，以及已匹配但几何改变；保留各类/IoU、145/455、旧正式 AP/区间和共同分数/名次变化。无新的 E05 匹配，无“只换分/只换名单”因果结论；仅在未来找到真实双侧逐候选上下文后另议，不用有限终态自填。精确末端键只描述数值相等，不冒充同物理来源。

## 线上结果是另一条链

[已归因用户手动比分](https://github.com/luqie0106/multimodal-object-detection/blob/e4bd0bca3c44fda4796501529ca1dd60f97936e8/research/h600_transfer_audit/submissions.csv)与真实生产摘要交叉核对。两独立包基于原 26 路、总重 46.5 的 61.7 RealHS，均显示 61.7，不意味着预测相同：A-raw SHA `1f92b505d9753513ee65ad605585fdd4270aa1f8cc8bbac56dde41c7a74f16c1` 真保持100,000席及原 SAM33/Agree20/HS，旧无残差单调映射接下游已改变20,510段名次，完整相对锚改变90,265，不能把 H600 S0 机制归给线上全部动作。W-only SHA `4e9c5a8c91d612c64dd7bfa2edce0bf365b32480115a7f89759b5ac30808921f` 则真做了26路前端和 SAM，S0新复现1,000图，最终共92,015精确类和几何键、14,759全字段重合，不能和本轮25路评价资产拼接。只读这些既有摘要，未打开生产包/Test1000内容。

## 运行交接

`prepare_manifest.py {araw,wonly} <本实现固定SHA> --core {5,6}` 仅打印 READY；`launch.sh mode 独立绝对目录 READY_SHA` 是原守卫、原重放锁、同主机 Linux systemd 的单核低优一发入口。由实际操作者准备路径、逐 SHA、独立验读和运行授权后进入。A-raw ≤480核秒/720活动秒；W-only ≤1,500核秒/2,100活动秒；两者分开核销，4GiB、256MiB、swap0/GPU0，既有 guard/系统 CPU<4 门都不改，无并发抢 L-R/B。Mac 只有源码夹具，没有完整同冻双池 / 原评分环境；不搬训练数据或正式运行。实测旧 rank 阶段四个已正式验证结果及70000原 OOF 读取及复核共15.06核秒，不代表本程序实测。A-raw 的新名单和老 W-only final 支持低成本，未作真数据计时。候选档案或 guard 失败即停，不自动换策略。所有新标签只用于正式指标。

独立调度审查机械修正：仅原队列**已由用户正常手停且无系统/释放 fence、无 running**，或**队列已自然运行完全部任务**才允许独立 CPU 发车。一个任务和下个任务切换时的空锁不能代替。发车前、原预约后、工作期间均检查；不暂停或恢复原队列、不改优先级、不取得 GPU 锁用于运行、不把本任务登记成现役 GPU 的 sidecar。实机操作员必须在既有安全窗里确定过渡：若更高优先 GPU 获批需要恢复，先结束本 sidecar，不为 CPU 保留启动时间。若有完整正规 sidecar 同行登记，仍需另版本明确验证；本执行入口保守地不使用该路径。systemd `RuntimeMaxSec` 取活动硬限减3秒，原 `TimeoutStopSec=3s` 计入同一限额。开发验证仅走无数据/真 E05 封存类型夹具，不改变任何科学对照。
