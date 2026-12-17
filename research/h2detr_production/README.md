# H2-DETR EMA → RealHS 生产接入（准备完成，尚未运行生产）

官方 [H2-DETR 源码](https://github.com/Intellindust-AI-Lab/H2-DETR/tree/decdc730f7b0a711d5f36fcd1bb0b4713b73b694)、[论文](https://arxiv.org/abs/2612.14489)、[模型资产](https://github.com/capsule2077/H2-DETR/releases/tag/v1)。独立于训练和调度：本目录不下载权重、不入队、不自动训练、不自动提交。生产资源独立于 120 GPU 分钟训练预算。

## 固定接法

- 与原训练端模块身份一致：原生 M/L/X YAML，RGB、PIL 双线性拉伸 1024²、ImageNet 标准化、12 类连续 ID、跳过额外骨干权重加载、原生 focal Top300、关闭 COCO 重映射。严格加载训练后 EMA；核对初始化权重 SHA、optimizer steps/EMA 步数、输入分辨率、源码提交及实际隔离源码清单。生产推理 FP32，显存/吞吐须实测。
- 每图固定整图和整图水平镜像各一次；坐标在归一化 xyxy 中镜像逆变换，clip 后以原 `[class,cx,cy,w,h,confidence]` 序列保存。两视图不增加票数，保持原生产 C3 分支的类内 NMS70，后端按既定阈值消费。不是两个独立加权来源。
- 用 H2 一次性替换同接口的 **RGB C3 ×4 直接票**，不增加第 27 路，不替换 IRX RGB+IR、不改 RF、不动 C4/Best79 原生旁路，总权重保留 46.5。冻结无额外扫参，也不声称 C3 换槽一定比互补加流更好。
- 从现有独立产线复用内容哈希匹配的 RealHS 精确锚点及 C3 换槽后端，完整运行 WBF、RealCredit/TransferExpanded、NMS90、SAM33、Agree20、HS、Top100 和 ZIP 验包。完整保留原 61.7。SAM 只匹配同图同提示缓存，变化提示重新推理。新包独立、不提交。

## 已完成 / 尚待完成

- `test_geometry.py` 两项 CPU 测试通过：镜像往返、裁剪及类/分数异常拦截；坐标契约与现有 `r38_r39_evaluate.unpack` 匹配。
- 真实生产后端源码与三个冻结资产清单，以只读方式从天选获取到隔离 fixture 项目；组件 SHA 全通过。使用模拟 EMA 标识及资源参数执行 materializer，实际生成完整独立目录，生成前编译所有 Python。未读取 Test1000、未运行其融合或 SAM、未读取初始权重内容。
- 权重同步：`weight_inventory.py` 只 stat 五个官方文件；大小以 release v1 API 官方资产对照。首次检查只到 VisDrone-M，80,080,343 字节符合 release 元数据；训练代理已完成一次真实 SHA 及 1024 全原生 CPU loss/AdamW，不重复读大文件。其余权重以实际同步为准。
- 等待**完整训练终态与 EMA**，再在真实 TX 环境对一个合成 RGB 执行模型/后处理和双视图 smoke。没有已训练 EMA，不可把本次契约测试写成真实推理准入。正式 GPU 投资须独立批准；首 32 图计入预算并外推，待估实测 GPU、墙钟、显存，不照抄论文 TensorRT 速度。

## 后续操作（需有生产授权与资源）

提供只读 manifest：`approval`（实际生产授权）、`implementation`（本实现 SHA）、`source_commit`（官方 pin）、`variant`、`config`、`endpoint`（项目内路径）、`endpoint_sha256`、`parent_sha256`、`optimizer_steps`、`upstream`（项目内路径）、`upstream_manifest`（在 upstream 父目录，相对文件名）、`upstream_manifest_sha256`、`limits`（单位见代码）。`upstream_manifest` 使用 `{"source_commit":"<official SHA>","files":{"relative/path":"SHA256"}}`，文件列表完整覆盖可加载的 Python 与配置。

`materialize.py --root <项目根> --manifest <manifest.json>` 只生成独立目录，不起服务。使用实际训练相同隔离环境执行 `CUDA_VISIBLE_DEVICES='' python -B <source>/native.py smoke`，工作目录为项目根，回执与 endpoint SHA 相绑定。只在通过真实 smoke、预算与数据访问获批后，才用 `one_shot.py spec` 生成原 FIFO 任务，由协调方单独登记。继承的正式服务墙钟硬限不超过 2095 秒；若实际生产资源需要放大，另行核实授权再调整，不自动更改固定上限。
