# CUT-EDGE｜独立于 RF-PHASE 的备选训练目标

**先提议 3 CPU 核分钟的 A700 支持审计；不申请直接训练。** 它不依赖相位、RF 种子结果或 B700 事后误差。此文件不是执行授权，不入队、不占天选资源、不使用 H600/Test1000。截止前若没有足够支持或机会窗口，保持关闭。

## 做的不是再加裁片，而是不把人造切口当真实边界

已核 [RF-DETR 1.12.1 的实际裁剪](https://github.com/roboflow/rf-detr/blob/f29e2a8bbb7cdcb8920bf74a335062f88a35046d/src/rfdetr/datasets/_torchvision.py#L548-L613)：随机 crop 让框随裁窗几何变换并按相交大小保留；随后 resize、归一化，原生匹配后标准回归对变换后框的四边无可见性区分。[有效 RF A700 配置](https://github.com/luqie0106/multimodal-object-detection/blob/af2e77b3fa1276154eba1d060e4e665cf70e7624/research/rf_night/execute/original_a.json) 的 scale_jitter 与 [原生默认增强](https://github.com/roboflow/rf-detr/blob/f29e2a8bbb7cdcb8920bf74a335062f88a35046d/src/rfdetr/datasets/coco.py#L1054-L1087)允许随机先缩再 crop；裁去的框边有一个可靠但原生训练未使用的状态：**左边落在窗外**不等于左边确切位于窗界。保留所有原生留存正例（对象存在、类别及可见框边位置仍有监督），只在**人为切边**把位置等式换成不等式。真实图片边缘、合法框裁剪、普通未截断 GT 不动；不根据坐标接近 0 或 1 猜状态。

[主项目 R30 到 R37](../../docs/MMD_R30_astra_research.md#L290-L304) 明确保留裁到窗内的所有相交标签，增加输入视野尺度而非改变该目标。63.95% 是旧固定 .625 窗的含截断图比例，**不是** RF 原生训练的目标级比例。R10 的单亲本边界选择与强池迁移是测试侧后处理，不是这个损失。这里只引入已知变换下的可见性约束，不扩输入、不伪造缺失边、不挑 GT 子群改权重；[CVPR CABB 有先例](https://openaccess.thecvf.com/content/CVPR2021/html/Porzi_Improving_Panoptic_Segmentation_at_All_Scales_CVPR_2021_paper.html)，不称新发明。反证风险：裁窗上的可见框本就是有效监督，允许伸到窗外可能削弱几何校准；天然截断的标签语义可能与合成截断不同；而原 matcher 仍用原裁切框，机制或太弱。必须用正常部署尺度的正式 AP 裁决。

## C0 没有训练：只问原生风险是否有支持

仅用 A700 权威标注、源尺寸与原生几何采样分布做 8 次固定种子变换/图（按 stem+0…7 独立，不访问 RGB，不声称复现某次训练 RNG），复用原生 resize/crop 参数和保留条件。记录人工裁口前后同一检测实例；裁窗侧必须是图片内部且未裁前目标确实跨该边，水平翻转左右标记同步。跳过天生越界歧义（不把它们算支持）。报全部 retained GT 曝光、人工截断占比、方向、原实例和场景支持；自然触边、空窗、删除实例单列。至少 8% retained 曝光、100 个原 GT、40 个场景真的拥有至少一条人工截边，且逐行保留原生类别/框 identity，才提训练送审。预算 CPU 3 核分钟、墙钟 5 分、RAM 2 GiB、盘 0.05 GiB、零 GPU；单核低优先级、无 swap。支持不足即停；过门也只是修改的信号覆盖，不是 AP 证据。

## C1 另审：严格匹配训练、原生推理

- 两臂均 [原 RF2 A700 配置](https://github.com/luqie0106/multimodal-object-detection/blob/b6c98b058103a0168a97daa9a05a1e5ad7362500/research/rf_night/PROTOCOL.md#L5-L12)，seed0、重新载官方 Medium COCO MD5 7223f764a87b863f02eb8d52bf0ce2ee，A700 同增强 RNG/输入/正例、物理 batch2 / 累积8、同 LR/AMP/EMA/正规 e50 与 2,200 边界；不续训，不等相位探针，不选训练轮。共同记录四边人工遮断 bit，从 crop 前坐标随原 keep/flip/pack 按原 target index 传播，不能按类别或框排序拼接。对照原损失；实验仅改末层原 L1/GIoU 的 box operand，matcher、IA-BCE 的 detach IoU 目标、aux/enc、分母及归一化不变。
- 实验末层匹配预测框 p 在 xyxy 中做单侧投影：左/上人工截边用 max(p_edge, cut)，右/下用 min(p_edge, cut)，仅该边已经越过切口时投回切口，从而不再罚越出裁窗的一侧；未合乎不等式者照旧受罚。自然边不处理。若合成框因严重错位而非正面积，则该行使用原 p，计数并报告；不得把 NaN 当回退。用同一投影框换回 cxcywh 计算原 L1、原 GIoU；只把裁窗上可观测的约束变成目标，不改变回归权、正样本数或类别。自动混精下末层损失同精度门槛；准入验证正常内框不变，截边投影规避一侧惩罚、另一侧仍有梯度，合法有效更新；不能因为理论等价或工程成功放行增益。
- 主读数：B700 一次常规单视图，F/R/D=2/4/4 只替换 RF 单槽，原 NMS70/WBF .75/Top100/E05；相对两臂原损失对照和历史 P 都分别至少 +.10 pp，600 组同场景配对区间两下界>0、原五折均 ≥4 折正、mAP10 两者均正；ΔAP50、ΔAP95 均≥−.10 pp、ΔAP90+ΔAP95>0，各相对 .90/.95 原取胜损伤≤5%。按事前规则报告完整和靠真实边界对象两层、正常全图总体为唯一主量，不从子层定模型。单种子同一 B700 是开发否决、非独立确认，不直接买 Full。
- 建议顶线每臂 GPU 120 分 / CPU 185 核分 / 墙钟 150 分 / 持续 9 GiB RAM、3.8 GiB reserved、峰值新盘 4 GiB。按 RF2 实测 87.05 GPU 分/131.02 核分预算，计 provenance 10% 加安全余量 20% 后向上取整；前 160 微批计入正式预算后外推、超限不减轮。另须约 2–4 小时实装并证实 mask 能穿过 pack；没有真实回执，不承诺。两臂与审计约 4 小时 GPU，只在 12/22 前有明确余量才提方案；若 RF 已学习到可靠的人造边界判别，或只有截断 AP 调整没有正常 E05 受益，就不再追加剂量、改 matcher 或开生产。全部过门后再单独审 Full（另预估 GPU 315 分）和成熟池固定槽，按新的生产候选正式审批。
