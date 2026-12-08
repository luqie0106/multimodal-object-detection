# R38 / R39 统一候选评价接口

默认基准 **V16（正式59.1%，用户回报）**；默认单项接入是完整V16后追加新亲本全图源×4。R34 H600已参与Train2000，不因训练内分数自动晋升基准。本文件是工程接口，不含新的模型成绩。

## 候选与跨机契约

模型所在机器执行FP32原生推理，RGB直缩1024；R38使用ImageNet归一化，R39按其官方配置。官方query×class top300、阈值0、原图xyxy裁边后归一化；仅剔除裁边后零面积的无效框，保持原生行序。`candidates.json.gz`为`{stem: [[class,cx,cy,w,h,confidence], ...]}`，每图≤300行。类别严格为`e05_competition_eval.CLASSES`。

同目录`report.json`包含：`split=H600`、`training_images=1400`、`h600_training_overlap=false`、`checkpoint_epoch=100`、`classes`、`images=600`、`image_stems`、`candidate_sha256`、`checkpoint_sha256`及完整`identity`、`inference`。导出端负责读取/核验模型与EMA权重，接收端核验报告和候选字节，**无需原checkpoint路径存在**。

还需导出端写入`candidate_contract`：版本`mmd-native-rgb1024-v1`、模型`R38-DEIMv2-X`或`R39-DEIM-D-FINE-X`、weights=`Final100-EMA`、color=`RGB`、input_size=`[1024,1024]`、precision=`FP32`、topk=`300`、nms=`false`、coordinates=`clipped-original-normalized-cxcywh`；normalization分别为`ImageNet`及`unit-range`。评分端严格核对此最小原生合同，不接受仅有任意非空身份描述的其他导出。

评分不改写真实预测以消除跨设备差异。近并列顺序交换和合理浮点差异保留；模型、输入、类序、坐标及原生流程才是边界契约。基准逐行重放一致图数只作诊断，不作为不同GPU候选逐行相等的门槛。

## 使用方式

项目根目录、可用CPU评分环境（NumPy、ensemble-boxes、scikit-learn、joblib、threadpoolctl）。冻结头由scikit-learn 1.7.2产生，加载它时使用相同版本；生产历史NumPy1.26.4、ensemble-boxes1.0.11、joblib1.6.0，Mac实测joblib1.5.3。无torch依赖，不用训练环境升级这些包。

```bash
# 完整融合资产持有机在正式训练前核对资产字节，不计算AP
python r38_r39_evaluate.py --check --output runs/evaluation/r38-r39-assets

# 服务器只做单模时，预检查与评分使用相同标签/尺寸输入覆盖
python r38_r39_evaluate.py --check --single-only --output runs/r39/score-assets \
  --labels-dir /data/Train2000/labels --dimensions-from-coco /data/mmd-coco/val.json

# 模型所在服务器：训练后立即单模统一评分，使用原始YOLO标签而非被裁剪过的COCO框
python r38_r39_evaluate.py --candidates runs/r39/endpoint \
  --output runs/r39/eval-single --single-only \
  --labels-dir /data/Train2000/labels --dimensions-from-coco /data/mmd-coco/val.json

# 持有V16完整历史资产的机器：默认单模、V16、V16+新源×4及覆盖留存
python r38_r39_evaluate.py --candidates runs/incoming/r39/endpoint \
  --output runs/evaluation/r39-v16 --asset-root .

# 只有有明确依据并事先选择时，追加一个X槽位替换对照；不扫权重
python r38_r39_evaluate.py --candidates runs/incoming/r39/endpoint \
  --output runs/evaluation/r39-v16-replace --replace-x
```

`mmd_r38_r39_v16.json`给出完整资产路径及SHA；前15流复用哈希固定的R14索引，后四流是FullLocal-A、R6、R7、XFinal。原19路总权重20.5，新增后24.5。类内NMS .70、新源只一次；WBF .75 avg、R6/R7原证人、原五折RealCredit头、cutoff、pretop200和top100均保持。`r38_r39_credit.py`仅移出原研究脚本内的数值表达式以去掉Windows导入限制；原R31/R32源码保持原样。

生产融合调用接口：`r38_r39_credit.add_parent(per, weights, r6, r7, native, head)`。`per/weights`为已获准生产基准的完整有序post-NMS流，`r6/r7`为已NMS证人，`native`为新源原生未NMS候选；返回最终100框。生产传原全H600部署头，H600评价传对应原折外头，二者不得混用。本次只交付接口，Test1000冻结接入与提交仍需后续授权。

若届时用户明确批准新的生产基准，另存一份`--baseline-spec`，绑定其候选、权重、头、fold及SHA，`training_overlap`如实标为true；不修改旧V16定义。当前接口支持相同RealCredit生产结构的成员更新；生产结构若改变，应按批准方案适配，而非把任意系统冒称V16。R38、R39使用同一份明确基准配置。带R34的H600比较只作比赛探索/训练内诊断，不作独立泛化结论、融合权重搜索或checkpoint选择。

## 输出与解释

- 单模raw/top100、单模NMS70/top100、当前基准、新源add4（可选一个replace）的候选及SHA。
- 统一比赛mAP50–95、AP50/75/90/95、逐类完整IoU表。
- 原图面积32²/96²分组的中小目标同类最大IoU覆盖，**不是COCO APs**。
- 新源相对实际输入池的新增高IoU GT覆盖、NMS后保留、实际融合top100后该GT是否仍被覆盖。它不是“原候选身份原样存活”，也不是一对一召回或可兑现AP。
- 环境、基准配置、候选及源码身份，完整日志由调用编排持久化。

Train1400的H600仍具图像留出价值，但有历史选择及共享场景偏差；所有新配方比赛价值与科学因果结论分列。Test1000导出仅服务另获批准的冻结生产，评分入口拒绝Test1000。

## 本地准入

`tests/test_r38_r39_evaluate.py`使用已有Mac fusion环境执行，最终6项通过：从原件AST取出的32维特征逐值相等、无checkpoint跨机候选验证及近并列原序保留、坏SHA/Test/Train2000/非Final/错误色序拒绝、尺度与新增覆盖留存、原19流权重/五折、可移植融合与生产API（合成预测器fixture）、单模预检查使用原标签及COCO尺寸覆盖。没有拟合真实头、读取Test1000或新增模型推理。

已只读拉回本地缺少的V16候选及五折头，完整评分资产哈希预检查通过；随后仅用历史固定8图检查移植后的真实19流融合，**8/8图、800框与原V16逐值相等**，8.91秒、峰值RSS约551MiB。原件：[v16_eight_cpu.json](evidence/r38_r39/v16_eight_cpu.json)。没有重算600图AP、拟合头或追加科研矩阵；这项逐值检查验证代码迁移，不施加于不同GPU的新模型导出。WBF保留旧退化框告警并按既有实现处理，没有改写历史候选。

一次SCP前台总超时留下未完成X候选；哈希验收识别并拒绝该文件，保留`runs/`内中断副本，重新传输到临时路径、核对冻结SHA后发布成功。没有远端推理或图像处理。最终新模型尚未产生，单模/融合真实分数待训练后按上面命令交付。
