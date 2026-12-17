# NRF | 原生候选关系融合，CPU 准入完成

[原论文 / CVPR 2018](https://openaccess.thecvf.com/content_cvpr_2018/html/Hu_Relation_Networks_for_CVPR_2018_paper.html) · [作者代码](https://github.com/msracver/Relation-Networks-for-Object-Detection)。借鉴对象间关系及重复抑制，不复现旧 MXNet 架构。输入是三套冻结检测器真实最终 decoder query 特征及其原生候选，不用 ROI 池化代理或固定融合席位特征。

- 端点：历史 A700 R20 D_A x100 EMA、ECDet F_A x50 EMA、R20 RF-M x50 EMA。三个模型只见 A700 训练。候选头训练用 B700 与全部 H600 场景不重叠的 243 图（163 场景、1851 GT）；锁定评价用 H600 与父 A700 场景不重叠的 371 图（259 场景、2534 GT）。只按既有场景分组筛查，不按类别、难度或效果。B 内 UAV/tricycle 各只有一个 GT，H 内 tricycle 只有两个，报告低支持度。无 Test1000，无 H600 拟合。
- 从三路实际分类头输入拦截同一最终 query，用原生 Top300 选择规则将 query_id×class_id 精确映射回原框、最终分类响应及特征。同一 query 的多个类是不同候选，绝不把排名当 query ID。ECDet/DEIM 使用 [W,H]、RF [H,W]，分别核对。背景类仅按旧 RF 入口剔除。不预先跨源消重、不平均、不回归框。
- 64 维、4 头注意力，加入 IoU 消息偏置，在全候选间竞争；用类别一致、十档 IoU 阈值效用的一对一 Hungarian 匹配建立目标。只训关系头，四轮固定训练。Top100 直接来自原生框，类别和坐标原样，只有分数由关系网络决定，无额外评分头、NMS 或 WBF。R20–34 修改簇内几何或有限动作，R44 改信用，PBJ 决定既有框对，均不等同真实 query 特征在全候选范围融合。
- 正式评价保存三单模、原分数跨源合并 NMS70、三源等权 WBF75（仅对照）和 NRF 的实际 mAP50–95。第一阶段不宣称成熟 26 流收益、不自动生产。

## 实测准入、预算和状态

三种原生模型对同一官方 B 图均完成严格权重加载和真实 CPU 前向。挂钩开关前后的原生 logits/boxes 逐张量相等；D/E/R 各 300 条、256 维真实末层特征，分别消耗 CPU 核秒 16.93 / 16.81 / 9.24，墙钟秒 16.94 / 17.30 / 9.25。端到端关系训练单步：900 候选、3 个一对一正例，loss 有限、注意力参数实际更新；直接 Top100 的全部几何值按原生行逐值校验。没有 AP，也没用 H600 结果决定配置。

已批准 GPU 30 分钟（含重导、关系头训练、holdout 导出）。服务硬控 CPU 30 核分钟、墙钟 40 分钟、RAM 9 GiB、CUDA reserved 4 GiB、新盘 1 GiB、无 swap；首 32 图计入开销并执行实际阶段外推。参考旧 D/R/EC 导出、614 张严格划分图及 feature 体积，估整项 10–20 GPU 分钟，尚未实测 RTX 实际特征导出吞吐、显存及收敛。阶段服务保留四分钟给固定关系头剂量和 H 导出，不达资源门不删实验臂。失败保留已完成资产。

冻结 spec SHA256 0d0f98cb1cbbbadb0ad3d19e1efe719f02732e62214d399c436f21653c5b7a7b，封套 c357ce545cc46e7d6e14f90b8d605524aa6aebf5a87d9437dab6078e5c753165。已在原 FIFO 实际登记 #101，紧随 Co-DINO；前态和回读见 queued.json。未直接启动、不抢占。若必须在下发前回退，仅取消仍 queued 的 NRF 本项，不覆盖整队快照。不额外采购。原始资产、权重和图片不发布到 GitHub。
