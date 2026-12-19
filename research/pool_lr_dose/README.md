# 61.7 / LB61.8 成熟成员学习率与有效更新审计

**裁决：不支持全池通用提 LR。** L E6 的剂量保守是事实，不是欠训的因果结论；B E10 新头的 LR 明显更高，而某些晚层回归矩阵的净移动仍接近纯 AdamW 衰减。RF、DEIM、ECDet 的实际组和时钟不同，不能拿总轮数或 LR 系数比较有效监督。本次只读源、收据、标量日志；零 GPU、训练、评分、重放，无 Test1000 预测读取。

## 身份和口径

- 原 61.7 IRX RealHS：26路，总 WBF 权重46.5，19个端点、18条真正轨迹。LB61.8 保留全部26路，加 L E6/B E10 各×2，共28路、总50.5，21端点、20轨迹。TTA/分辨率/裁块不算独立权重；LT Final与Best两个端点同一轨迹。
- 61.7 中真正 Train2000 Full 为11路/7端点：B2Long两路、R0一路、R1四路、RT/RF/R34/C4各一路。Train2000 包含 H600，不能称独立定位结果。旧 P13-swap3 的 ECDet RGB Full、独立 IRX Full50 不在61.7或LB母体；实际母体 IRX Train1400。
- Clean1400 同源代理：删除 R34，其他 Full 角色使用各自绑定的 Train1400，25路/18端点/17轨迹；六路 YOLO 用 Last150，不用按 H600 选的 Best，R0 历史 Best 和 Last 权重**张量**等价不等于文件 SHA 相同。另有成熟 P2E2/P13E2 原各25路、权重38.5/42.5，使用 RF 原生 Final、历史C4 Final100及真实 IRX Train1400，Clean的 RF E50、C4 Final120 不可替；+LB各27路、42.5/46.5。
- [逐槽端点](slots.tsv) 的 0–25 是真实生产角色；L/B 附列仅为 LB。下表实测为运行时组、端点读回或逐轮实录。逐轮快照不是连续轨迹；最大 Adam tensor step 是可见计数上限，不代表每个参数都接受同样更新。— 表示未找到与指定端点绑定的可用紧凑原件，不以配方默认填补。

## 每条真实轨迹与固定对应端点

|端点、数据|训练时钟、实际/配方 LR|初始化和可信边界|
|---|---|---|
|A d83f2c95 / B 537cb7cd，BT1 T1400|各60e，b4/nbs16，三组实际每轮峰约6.03799e−4、E60末1.65625e−5；optimizer:auto 输入 .01 不是实际 LR。|共同 YOLO11s COCO 85a76fe8，A RGBDT/B RGB 两次训练。两端点是 Best，E60末不是 Best点LR；精确更新及梯度—。|
|B2Long Full 038c6d59 / R0 Full 775015f3 / R1 Full 74491deb，T2000|三条独立150e；AdamW b4/nbs16、前三轮 warmup、linear lrf=.01，组名义6.25e−4、CSV逐轮峰6.16339e−4，E150末1.0375e−5。R1 原回执 Adam19,091、EMA19,104，另两条不沿用该计数。|均从 COCO 85a76fe8，不是旧 T1400 Best 续训。每步 skip/动量作用—。|
|B2Long 9ef4bf77 / R0 3200a1eb / R1 33db7870，Clean T1400|Last150，三组 CSV 轮峰约6.16163e−4、E150末1.0375e−5。原 Best分别在142/150/130，与本次 Last 不同。|同官方 COCO 初始化，分别独立；R0允许历史等张量端点，非不同种子。逐步更新—。|
|RT-DETR-L Full 73dd9f4c / Clean ecd11482|各100e，AdamW b2/nbs16，warmup3、linear lrf .1，三组逐轮峰9.81673e−5/9.81532e−5、末均1.09e−5。|两条原生 RT 独立路线，不是 R45；同身份选轮和成功步的读取/梯度—。|
|D 7b4be3a3，T1400|DEIM-L 100e/1024/b2a1；最大 Adam69,966、EMA70,000、末微69,999。有效组峰[1.5625e−6,3.125e−5,3.125e−5]，末各半，warm2100、flat50、尾12。|原 DEIM-D-FINE COCO L a9ac1f9b。不能从 EMA-Adam 差硬报全组 AMP skip。|
|RF Full f1d0f8c6，T2000|E50是100e计划中点附近，b2a8，每轮125边界，warm250、cosine floor .1。6,250边界/6,241成功/9 FP16跳步/6,241EMA。28组E50末均为实测峰的0.5644232099×；[28组完整参数](rf_full_groups.tsv)。|COCO RF-Medium，未冻主干。学习率最低3.23256e−6、主组1e−4、独立projector 7e−5；配置 lr_encoder=1.5e−4 不等于实际。9次精确索引—，不假造已应用Ση。|
|RF T1400 Final100 ba464af6 / Clean E50 2e08b764|Final100 max Adam8,788/EMA8,800；成熟 P2/P13 为 Final100，Clean 是同原训练的原始 E50。|官方 native M；历史 E50 组别/步数无足够同身份原件，禁套 Full 实际28组。|
|W 9c07f225，T1400|Best87 多视图同权重。全100e轨迹 max Adam8,791/EMA8,800，四组峰[6.25e−6×2,2.5e−4×2]，E100实测各半，warm2100/flat50/尾8；不是 Best87 端点实效 LR。|官方 DINOv3-L COCO，归档 Final2a706270 与本 Best 不可换。|
|R6 48e24848 / R7 0bacecc1|R6 D-FINE-L RGBIR 640 b8、E50 stage2 best；R7 DEIMv2-L RGBIR 1024 Final100、EMA8,800。实际 LR 向量、成功时钟和梯度—。|不同队友亲本，在真实池又做信用见证，但不是多份模型；不以通用配置填空。|
|XFinal 592ccd9c T1400 / C3 cb8e887c T1400混合 / R34 a99c8392 T2000|三条 DEIMv2-X 100e。四组峰[5e−6×2,2.5e−4×2]，末[2.5e−6×2,1.25e−4×2]；XFinal max Adam/EMA=8,791/8,800；C3=8,790/8,790；R34=12,489/12,500，末微99,999。A8；T1400 warm2,100微步，R34 warm3,000。|共同官方 DINOv3-X COCO，独立跑而非续训；C3 1,050整图+350裁片，R34真Full。原主项目 R28 XFinal 与 Kiro 本轮R28无关。|
|Best79 0f271d57，队友原 RGBIR1280|DEIMv2-L 的 H600 选中 E79，与 R7 独立；归档同轨 Final100的EMA8,800不是 E79 端点步数。实际 LR、Best optimizer状态—。|原 E79/BF 仅按封存同源候选认定，不从同类模型或公开模板移用。|
|C4Full120 45e7e8e0，T2000 / Clean C4 4279eb97、成熟 C4 Final100，T1400|Full E120 15,000边界、14 AMP skipped，max Adam和EMA14,986，末微119,999；实效峰[1.25e−6,1.25e−4,1.25e−4]，末[6.25e−7,6.25e−5,6.25e−5]，不拿配方字段 gamma=1 覆盖实际。Clean120 接续原 T1400 C4 Final100，不从 Full 来；T1400续段的完整实效向量—。|Full 从官方DEIM–D-FINE-X HGNetv2-B5 Obj365→COCO f240a112独立初始化，两个训练轨迹。C4 WBF和原生候选旁路同源。|
|R45 Final 348aa4ad / Best dcb79fd7，T1400|同一全骨干 LT-DETR-L 轨迹，Final72 6,300、Best5,244成功更新；b1a16、BF16无scaler。AdamW 参考bs32峰5e−4×sqrt(.5)=3.535534e−4，骨干×.05=1.767767e−5；warm262起始0、flat3150、尾700。末组向量此次未独立重读。|官方 COCO。Windows→Linux 真保持 Adam FP32 moments（1,616步原冷恢复见证），不重启时钟。首零LR不能读成冻住；原资源准入也记录真实净移动。|
|IRX 1eb8c454，T1400 真母体 / IRX Full 12a8108c，T2000非现母体|E50调用35,000/50,000及同数EMA；分别34,999/49,999非零LR调用，BF16无scaler。七组峰：backbone2.5e−6×2，encoder与box/FDR 5e−5×2，新class/DN 5e−4×2，IR 5e−5×1；WD .000125/0，IR有WD；warm2000、flat24、尾2、gamma.5。|O365→COCO be9c77cd，非类别严格加载，分类和DN重置，IR零初始保端点。真实G0梯度L2 .03422579、IR参数净变化 .00179968、EMA .00179788。旧 RGB ECDet Full 1fbfbf7f 50,000调用、六组无IR，独立旧swap3，不算现在母体。|
|Swin-L E6 6df1872d，T1400/LB|4,200步 b1a2，冻结全部骨干；单组AdamW356 状态，wd.0001，峰1e−5、末1e−6，200线性warm+4000 cosine，Ση=.0231。有实际损失/梯度回执。|官方 COCO；E7不等于线上 E6。骨干在这条轨迹的有效 LR=0，不能与 B 解冻stage3剂量类比。|
|Swin-B E10 8d6cbb8e，T1400/LB|7,000步，六组：stage3两组1e−5、继承组两组2.5e−5、新head两组1e−4，wd.05/0，末均各峰.1；Ση为 .0383551/.09588775/.383551。末窗口真实 preclip stage3/encoder/decoder L2 16.11/67.37/14.04，非每回归子层。|官方 COCO，仅stage3解冻；386 Adam状态冷恢复已经验证。E20等后续不是线上E10。|

## 为什么不能从剂量直接推出性能

AdamW 在没有数据梯度且仍执行的路径上的机械缩放是 prod(1−η·λ)。应同名、同 shape、同训练权重/EMA语义比较；净变化不能决定逐步梯度。B E10 独立审计看见 L5 三个回归矩阵相对初态移动 .47811/.47817/.47806%，仅衰减预测 .478291%；末三层真实样本的中位 reference 移动约 .01167/.00549/.00123px。它支持 L5 某些矩阵的历史**净移动**主要像衰减，既不是训练梯度全0的证明，也不能把夹具上 final-bias 有梯度当正式训练实测。IRX 的真实非零梯度/净移动是相反的已观测例子；同样不证明后程的实效最佳。

**[Kiro R28](https://github.com/LouisLu010/multimodal-object-detection/blob/72177d1ec6f6f3b94d1ce37b7f9439b78f7be1d3/research/kiro/reports/20261219-round28-codetr-dose-multihead.md)** 关于按实效组记录剂量的建议可复用；“剂量是最大缺陷”证据不足。L 同权重光改推理路径 standalone +2.7903 pp，却不传递强池，这是单独事实，不能在同一次实验同时改训练精度、LR与Adam状态并归因给其中一项。要验证剂量，才需要同一真实断点、同真实数据顺序/精度/更新数、保留 moments及计数、只改变一条预登记剂量曲线 vs 原连续基线。不接受把清 Adam 当必选，新分组若无法准确映射需明确独立变量。正式 mAP 为主，梯度覆盖和 decay-adjusted update 为解释。不要干扰已批 L-R/H2。

B 优先保原生路径、验证新局部回归监督能否实际流入；不是全 head 机械加 LR。原120图 RoI→aux 重用已报真实5.60%、洗牌9.86%、原生45.58%，不宜原样重做；另一 ATSS接口仍未证实。ReDo/LoRA只是可能研究方向。常规端点可优先用已封存早/中/晚数据；DEIM-L原生 E25/E50的实测49.1473/52.0999%低于 E100，但不等于强池边际，亦不能推广到其他模型。

## 证据

- [原锚和 LB](https://github.com/luqie0106/multimodal-object-detection/blob/89e3744c2d2272d5535aae0d2387ca92919a53e0/docs/MMD_WBF_review_20261218.md)、[Clean25 槽身份](https://github.com/luqie0106/multimodal-object-detection/blob/211a194e7184ab39c9cd3b6614275a9ac2985174/research/clean1400_homology/stream_inventory.json)、主仓 docs/MMD_R38_R39_evaluation.md 和 docs/MMD_R38_Round8_production_decision.md。
- [Swin 独立曲线读回](https://github.com/luqie0106/multimodal-object-detection/blob/4f1ce98484e0ec9522aad9df692d7859301171f6/research/swin_lr_audit/20261218.md)、[B晚回归证据](https://github.com/luqie0106/multimodal-object-detection/blob/08bc54b0641c1ee2c0b3fcb347b074c684e1cbec/research/b_last_residual/README.md)，R45 的 implementation/Linux_recovery 项目文档；各真实模型的封存 provenance、effective config、epoch 紧凑标量和 complete（RF Full 另有实际 parameter_groups、progress）。
- 只读取265项事先限定的小配置/元数据，约1.98MB，TX 读约1秒，其余在 Mac；无模型/标签/候选全体加载，无新增评分、训、队列或生产改动。
