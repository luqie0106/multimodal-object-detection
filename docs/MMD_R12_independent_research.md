# MMD R12：RF-DETR 独立研究与实施决定

日期：2026-11-27（日本时间）。正式比赛基准 **52.9%，25/101**；第20名53.7%，第一名61.9%。目标继续保持55% → 60% → 65% → 70%；截止2026-12-27。本报告不把H600指标当作线上成绩预测。

## 结论与研究终止

RF-DETR值得作为独立、有限的异构候选实验：窗口化DINOv2视觉Transformer骨干与集合预测，和YOLO11的卷积密集检测、RT-DETR的混合编码器、DEIM-D-FINE的细粒度分布定位及DenseO2O训练机制具有差异。差异可能带来独有命中、不同的框排序与高IoU互补，也可能在本数据的小目标上损失细节。上述提分价值是可证伪假设，尚无MMD实测。

冻结首轮候选为 **RFDETRMedium，768，AMP FP16，gradient checkpointing，物理batch2/累积8，100 epochs**。采用官方AdamW、分层学习率衰减和增强管线，显式固定cosine/min_factor=.1、warmup2、lr1e-4、encoder lr1.5e-4、weight_decay1e-4。有效batch16不等价于物理batch16。关闭空间多尺度及expanded_scales，使显存边界可测；保留官方训练中的翻转/随机尺寸裁剪增强。Medium的额外decoder深度和768输入是容量/细节的试验选择，不能据此声称优于Small。100轮用于避免机械沿用24轮，同时给本轮固定训练预算；没有声称100轮已验证收敛。

显存候选只按以下顺序做准入，**首个通过者正式训练一次**：M768 b2/a8 → M768 b1/a16 → M640 b1/a16 → S640 b1/a16。仅真实OOM或实测reserved余量不足512MiB触发下一项；API/数据/恢复错误必须修复，不能靠降规模掩盖。更大模型/更高输入暂不增加搜索。没有RTX5050 Laptop 8GB上的RF或DEIM显存/速度实测。

截至本地交付，模型、依赖方案、显存门槛、恢复/导出和固定融合实验均已确定，研究到此结束。剩余不确定性进入Windows CPU验收与真实CUDA Smoke。

## 固定版本与证据

官方tag `1.12.1`解析到commit `f29e2a8bbb7cdcb8920bf74a335062f88a35046d`。通过GitHub连接读取该ref的pyproject、config、detr、trainer、module_model、module_data、COCO loader、weight registry和EMA callback；源码审查副本在忽略的 `runs/val/mmd-r12-source-audit/`。安装固定 `rfdetr[train]==1.12.1`；`mmd_r12_rf_source.json`记录关键源码归一化SHA256，Windows安装后逐项核对，不依赖Windows Git。安装解析计划的wheel URL/SHA256与freeze另行记录。未在本机安装RF包，未把develop文档当作固定版本执行证据。

官方固定源码要求Python>=3.10、torch>=2.2、torchvision>=.17、transformers>=5.1,<6；现有Windows2.7.1+cu128/.22.1+cu128满足元数据下界，**精确Windows训练运行时仍未验证**。DEIM锁定transformers4.51.3，属于实际版本冲突，不能在同一个site-packages中安全共存。

本地fusion仅用于CPU回归，其torch为2.1.2；它不是目标Windows fusion，也不是RF运行环境。用户最新Windows fusion为torch2.12.0.dev20260408+cu128/torchvision.27.0.dev20260407+cu128，整个任务不修改它。

## 权重来源、比赛边界

| 模型 | 官方权重地址 | 官方registry MD5 |
|---|---|---|
| RFDETRMedium | https://repo.roboflow.com/rfdetr/medium_coco/checkpoint_best_regular.pth | 7223f764a87b863f02eb8d52bf0ce2ee |
| RFDETRSmall | https://repo.roboflow.com/rfdetr/small_coco/checkpoint_best_regular.pth | fb37061c1af7bace359c91b723a8d5c1 |

下载后额外计算SHA256并写注册表，已存在的正确文件直接复用。模型/包Apache-2.0只说明软件许可；DINOv2官方model card说明骨干预训练数据为LVD-142M，因此“COCO检测权重”不能推出“只用过COCO数据”。目前没有比赛主办方允许这条完整预训练谱系的证据。**RF正式训练尚被合规性阻断**。活动路径 `weights/pretrained/rfdetr/compliance.json` 必须明确approved=true、完整lineage和非空证据；交付模板approved=false，程序不自行批准。

预先在Mac下载并传入Windows的方案覆盖DEIM Google Drive与RF Roboflow权重，见执行文档。RF模型构造显式使用本地完整检测checkpoint，恢复使用本地full checkpoint，不安排运行时访问GitHub或Hugging Face。如果固定版本实际仍请求远端骨干，视为离线身份契约失败并停止，不能擅自随机初始化或换权重。当前没有需要额外下载的HF权重清单。

## 磁盘紧张：独立依赖，共享Torch物理文件

采用NTFS原生文件硬链接，RF独立venv与独立目录，仅对DEIM已安装torch/torchvision wheel RECORD列出的包payload建立文件硬链接；`.dist-info`独立复制。依赖如Transformers在RF环境正常独立安装，不通过system-site-packages暴露整个DEIM环境，也不重装或覆盖DEIM Torch。Windows未验证前，不宣称NTFS实机通过；本地文件系统的硬链接、独立metadata、unlink安全及pip计划拒绝测试已通过。

这是操作系统文件共享，不是新的包管理器：只对两个固定包作一次共享，其他依赖交给pip。必须同卷；不支持时明确失败，不静默复制数GB。不添加junction/整环境PYTHONPATH路径泄漏。普通依赖优先清华源；Torch固定版本约束，先dry-run并拒绝任何包含torch/torchvision安装的计划，再用计划中确切wheel URL+SHA256、--no-deps/--require-hashes安装，避免二次解析改动Torch。Windows全依赖wheel可用性仍待真实解析；无wheel时停止，不引入Git或编译兜底。

硬链接能节约Torch payload的重复物理占用，但**不能隔离原地写操作**。任何一边原地编辑共享.py/.dll会影响另一边；后续不得对共享包使用pip --force-reinstall/升级或手动补丁。本任务的pip计划禁止这些操作，包metadata独立，unlink只删除RF路径。现有DEIM环境不被设置ACL/只读属性，也不被重新整理。普通import生成的pycache写入RF自己的目录，不覆盖已链接源码。

环境报告输出shared_logical_bytes、独立metadata字节、新增RF逻辑字节、Windows GetCompressedFileSizeW测得的新增文件分配字节，以及卷剩余空间；目录/MFT和pip缓存不纳入新增文件分配统计。实际数值尚无Windows结果，不能用wheel压缩体积替代。完全独立安装的额外Torch磁盘成本约等于同一报告中的shared_logical_bytes（压缩/簇分配不同会有差异），不是凭空估计固定GB数。硬链接的原地写风险如不能接受，应改为完整独立安装并承担该实测成本；当前不会自动触发这项额外消耗。

RF保留last.ckpt每epoch覆盖保存；checkpoint_interval=101，100轮内不额外保留interval全状态归档。官方best轻量文件可能存在，但不用于H600选择或本轮候选。保留Smoke和失败checkpoint；正式训练前按Smoke实测checkpoint大小预留4倍+1GiB，覆盖临时文件/轻量权重/候选的工作空间估计，不声称是精确峰值。

## 数据、恢复与候选

复用R11固定Train1400/H600 COCO转换，RF Roboflow布局采用train/valid，12个category ID=0..11、原图pixel xywh；图像优先硬链接，跨卷才允许复制这批图像。记录原始RGB/label身份、注释哈希、图像ID和类顺序；正式开始前校验实际数据及权重，不能只信marker。

采用官方Lightning的RFDETRModelModule、RFDETRDataModule、build_trainer。项目只增加一个Callback，通过extra_callbacks附加，保留默认EMA/COCO/checkpoint callbacks。全程100轮调度不变：完整epoch1后停止，full last.ckpt恢复并完成epoch2后停止，再核对优化器/EMA/global step推进、LR/矩/scaler/scheduler恢复、FP32/finite状态和24图候选。正式run独立从官方初始化开始100轮，不把2轮Smoke调度改成100轮。停止为epoch边界协作停止；不在中间batch伪造完整epoch。

完整checkpoint保留模型、optimizer、scheduler、scaler、EMA callback、epoch/loops和身份。FP16仅用于AMP计算，保存前拒绝低精度或非有限的浮点张量，避免R7 optimizer二阶矩下溢和BN统计溢出。训练完成固定取epoch100的EMA：从full checkpoint的EMA callback状态提取，严格加载相同detector；不使用H600-best文件。H600每10轮的监控不能据此更改配方或挑epoch。

候选保留官方predict返回最多300行，threshold=0，FP32、无额外NMS/校准；固定官方builder为12个前景类别保留13个logit槽位；显式排除无前景映射的第12号保留槽，不丢弃任何前景低分候选。原图pixel xyxy转换为归一化cxcywh，只归一化一次。非有限/类别漂移/出界等在边界报错。cache格式与R11一致：每图 `[class,cx,cy,w,h,confidence]`，另有600图原始尺寸、训练/推理配置、checkpoint/初始化/数据/源码身份。共同评分器才施加conf>.001和最终每图100框。未读Test1000。

## 受控融合与解释

直接复用有效YOLO/RT原始缓存；不重新推理历史模型。RF单模型、F1直接加权1、替换r0_1024权重1槽位、F1+RT4的YOLO预算11中分配RF1（原YOLO乘10/11），沿用WBF .75、RT NMS .70。DEIM/RF联合固定各1，原YOLO乘9/11、RT4，总权重15；另做DEIM+RF等权。没有权重网格搜索。

输出mAP50–95、AP75/90/95、逐类指标、与YOLO11/YOLO26/RT的命中相关性、RF相对DEIM在IoU .5/.75/.9/.95的独有命中及共同漏检。小目标采用已有归一化GT面积<.001的命中诊断，**不是COCO pixel-area AP-small**。不以单模mAP作为唯一准入标准。沿用R11 +.3pp/高IoU边界只是后续统计复核入口，不能当成自动提交决定。

RF/DEIM自身Train1400与H600无训练重叠；H600长期用于历史模型/融合选择，整个组合不是全新独立留出。Train2000全量RTfull等模型不进入这套独立H600评分；如将来分析必须标为训练重叠诊断。任何Test1000训练/调参/模型选择都禁止。

## 队列及当前阻断项

新R12 Queue取代旧夜间编排：等R10 Job20261127-082551全部GPU阶段成功结束并释放互斥锁 → RT1400 TTA及评分 → 已准入DEIM100轮/导出评分 → 已准入RF100轮/导出评分 → 联合CPU评分。无IR正式任务、无重复原版D-FINE；DEIM L/M/S正式只选首个通过Smoke者。R11旧Queue也已取消IR自动阶段，单独IR入口/代码/配置/研究记录保留。

已准入可直接Queue；若睡前R10仍未完成，手动一次启动Queue -AutoAdmit，等待后自动按固定次序完成Smoke准入再训练。没有匹配Smoke不得正式训练，未通过的规模不会静默作为正式结果。20小时不设硬超时，健康训练顺延。已知独立内存/原生崩溃失败在子树清理、CUDA/系统健康恢复后继续下一独立实验；共享环境/数据身份/设备异常停止，未知错误不猜测可恢复。日志、退出码、有效checkpoint始终保留。

本地已验证：固定源码/API审查、Python编译、CPU回归、硬链接与pip计划拒绝逻辑。尚待Windows：依赖解析/导入及源码hash、NTFS共享及磁盘数值、PowerShell语法/任务执行、真实CUDA save-resume-export、显存余量、耗时和实际融合增益。DEIM最新依赖部署成功，但Job20261127-160534在Drive权重下载失败；离线Finalize/Prepare和DEIM准入仍待执行。RF预训练比赛合规性未确认。当前正式队列未达到可开训状态；没有启动任何CUDA。

## 一手来源

- 固定源码：https://github.com/roboflow/rf-detr/tree/f29e2a8bbb7cdcb8920bf74a335062f88a35046d
- 固定包：https://pypi.org/project/rfdetr/1.12.1/
- 训练接口（理解用，执行以固定源码为准）：https://rfdetr.roboflow.com/latest/learn/train/customization/
- 官方模型权重registry：上述commit `src/rfdetr/assets/model_weights.py`
- DINOv2 model card：https://github.com/facebookresearch/dinov2/blob/main/MODEL_CARD.md
- NTFS硬链接：https://learn.microsoft.com/en-us/windows/win32/fileio/hard-links-and-junctions
- DEIM固定README：本地R11源码审查快照，commit09d35d53d39ee3145a1e61e3a989b28b9468d1dd，COCO L/M/S行；未选O365-X。
