# 冻结：同族 PP-YOLOE-S VisDrone 与 COCO 的地面场景检验

PaddleDetection b25522a0 官方通用小模型 COCO（C）与直接从 C 微调的 VisDrone 同结构小模型（V），无训练。配置链接：[COCO](https://github.com/PaddlePaddle/PaddleDetection/blob/b25522a0f4bde8c80603f3ba5e3472059972e3b5/configs/ppyoloe/ppyoloe_crn_s_300e_coco.yml)、[VisDrone](https://github.com/PaddlePaddle/PaddleDetection/blob/b25522a0f4bde8c80603f3ba5e3472059972e3b5/configs/smalldet/visdrone/ppyoloe_crn_s_80e_visdrone.yml)。未采用更高 AP 的 SOD-S，因为其 transformer neck 与回归分布改变，不可隔离领域权重。V/C 均为 COCO 初始化体系，此处是完整微调模型对照，不是纯图像域效应。
- 使用相同单次全图 RGB，公开 EvalReader 固定 640×640、立方插值、RGB ImageNet 归一化。不切片、不翻转、不借任何已有框/GT。
- V 的 pedestrian、people → person；bicycle、car、tricycle 同名等价。带篷三轮、van、truck、bus、motor (二轮摩托) 主分析全部不映射，非等价类别不强合。C 保留上述相交的 person/bicycle/car；另记 VR（V 去三轮车，即共享词表）。W 只作为 V 的空间破坏对照：每个 V 框水平中心取 1−x，其余信息一律不变，检验原生位置。
- 所有源执行相同解码与合法词表内同类 NMS .70：置信度≥.001，每源类前1000原生格点，正面积框，原生最多300，官方Top100。按标注前封存的B700图像名单 seed46排序、每景首张、固定96个不同场景；读完盲候选再开 B700 标签和旧 A-fit F/R/D。禁止用真实标签挑图、类别、阈值、模型。先做首张真实输入及独立读回，再一次性产完整96。输出类/框/分数保存到内置NVMe。
- 指标为12类单模 mAP（不等于 H600 融合 AP）、十档 IoU 真 TP、旧流任意几何均缺及分类漏检的新增数、新增/损失、误报数及场景数。同容量对照只测试几何，V−C 可同时含目标域、权重及类别训练改变。无样本的类别不可推断。只报告已发生的数据，不消耗GPU、不访问Test1000。
