# B700 封存读表：SAM3 示例的几何补漏确实存在，但主要是精定位

此次不是再跑 SIB-1。历史[全链评分](https://github.com/luqie0106/multimodal-object-detection/blob/6ddc0cef/research/exemplar_sibling/sib1/RESULT.md)中，示例 E 比文本 N 的旧三族池高 **0.068137 pp**，比原池高 **0.120552 pp**；.75/.90/.95 最终严格事件 E 为 4/2/0，N 为 2/0/1，跨档后 E 共 4 景。先前“严格”定义中，程序 `max_iou` 匹配同类，旧流经过 NMS。它既不是当前成熟双池，也不是“旧流任意类的原始 900 框均未命中”。

这次以相同 B700 GT ID，连接原封存 E/N 输出、真实提示点对应的源实例、未截断/不分数过滤的 F/R/D 各 Top300 原生任意类几何，以及另一独立跨景 SIFT 三点模板的实际一对一匹配。一个候选必须命中正确种子以外的**另一同类对象**。每幅图每类至多一个 SIB 输出。以下都是原生阶段的不同 GT，不是正式池 TP。

| IoU | 全旧流几何缺口 | E 实际兄弟命中缺口 | N 命中缺口 | 两者共同 | E 独有且 SIFT 未命中 | N 独有且 SIFT 未命中 |
|---|---:|---:|---:|---:|---:|---:|
| .50 | 169 | 1 | 1 | 1 | 0 | 0 |
| .75 | 1,313 | 14 | 14 | 10 | 4（2 景，均灯） | 4 |
| .85 | 2,712 | 17 | 15 | 13 | 4（4 景，车与灯） | 2 |
| .90 | 3,598 | 22 | 19 | 15 | 7（7 景，4 类） | 4 |
| .95 | 4,549 | 16 | 16 | 11 | 5（5 景，3 类） | 5 |

**判断。** 旧实验并非“示例没有用”；.90 有 7 个不同场景的旧原生几何缺口由示例而非文本/SIFT 命中。但 .50 唯一实例为两臂共有，并不能归因示例。高档新增数不能跨档相加，更不能把其中七个写成当前母体的七个最终 TP。原实验的机械 10 景门不是本次决定依据；真正限制是 .50 新覆盖极少，尚未证明能从 #250 的强池兑现。现有证据不足以直接推荐 Test1000。也不支持把本轮低容量 NCC 未兑现外推到 SAM3 的学习式示例路径。CPU 0.08 核秒、峰值 36 MiB；没有读原图、重跑推理/原评分、占 GPU 或接触 H600/Test1000。[十档类别与场景聚合](capsule.json)。

**其他现成来源查重。** [SIFT](https://github.com/luqie0106/multimodal-object-detection/blob/6e7f49ab/research/final_exemplar/H600.md) 已出正式 H600，T−NULL 为 +.0285/+.0131 pp，但 .85/.90/.95 在两池共同新命中为 1/2/2，均为已见场景的灯；[Omni3D](https://github.com/luqie0106/multimodal-object-detection/blob/b8ad6c8a/research/final_omni3d/H600.md) 原生 2D 在未见景保住一个 .90 人，投影3D反不如同一检测器原生2D；[PACO](https://github.com/luqie0106/multimodal-object-detection/blob/cf3c8eee/research/final_paco/H600.md) 组装框 .85 五个、.90 四个独立原生位置，未在两个成熟池中转成共同新增 TP；[Mapillary](https://github.com/luqie0106/multimodal-object-detection/blob/2509b1b4/research/mapillary_native_1222/RESULT.md) B96 对 COCO 同类供体，38 个 .50 缺口无该供体独占。均不重算。

独立复核原 `6ddc0cef` 的 strict 实现：旧 `legacy` 明确包括各源 .001 过滤及同类 .70 NMS 后的行，**还包括 W0 最终 Top100**；`max_iou` 按同类。新读表的 N/E 都要求同一有效原种子及另一同类 GT，另以任意类、任意分数的 F/R/D 原生上限控制几何；两个定义不互换。
