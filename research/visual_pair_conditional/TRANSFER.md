# PBJ 现有视觉资产能否无新增计算迁移？

**不能。** 原先 −0.020787607 pp 只来自 B700（不含 Clean1400、Mixed25、REF26、P2E2、P13E2）。原 PBJ report 的范围字段就是 B700 proxy，未作独立成熟确认。

只读核验两个已封存小元数据，原图、预测、权重、标签均未读：

|输入|身份|规模|
|---|---|---:|
|PBJ 的 vision.json（只取 image_identities 内的 stem）|`c35054e09a5849eeb0085ec6c98d57e2821d927642a5949c8d16c2f16b75dc72`|700 个|
|Clean/Mixed/REF 三基准与成熟双池共用的 .e02-split/multimodal_val_30.txt（只取冻结图名）|`eff91a912bd953f812860ab6747b2c83f575b08ac9cb68e9f9a83ef32db771aa`|600 个|

去路径、取 stem，大小仍为 700 与 600，**交集 0**。同时 PBJ bank 是针对精确 B700 pair 预先在 19 个共同、独占和边缘区域做池化的均值，未保存可移植的全图特征栅格；历史 cache 仅 Numba 中间编译；oof.npz 不是可移植模型。即使有相同场景也不能对未见的新图或新框补几何、靠近邻接视觉、从已有折外预测倒推出拟合头。

合法迁移至少需要冻结 H600 的成熟候选行、原生坐标和同槽身份，再独立提取目标图/框区域特征，还要另有获批、事前冻结的合法学习/推断关系。当前不申请、不执行，不将 PBJ-COND 的条件诊断当成成熟 AP 或新增模型。Clean 三基准身份见 [独立固定回执](https://github.com/luqie0106/multimodal-object-detection/blob/4b9db775/research/clean1400_homology/STAGE1_RESULT.md)。
