# ECDet-X Projector：固定版本与实际分组核查

**已验证的是配方差，不是导致低 AP 的缺陷。当前不另开训练臂，不改 Full。**

## 证据链

1. ECDet Train1400 Final50 和实际 Full50 的 `run_receipt.json` 都固定 EdgeCrafter `d8752b75c9beaecfcdd0e5cd207bae3b6946ae23`。天选现存 source archive SHA-256 `a993e375964d476c61cddd81e5ac6cfe233b2b75b6b86a98d97ce4e50cc8606a` 与 [原始部署回执](../../../docs/evidence/ecdet_x_20261209/tx_cpu_stage_02/prepare_source_receipt.json) 一致。只读取了源码文本、配置和回执，未加载或传输权重、未执行生产。
2. 固定源码 [modeling.py:16–25](https://github.com/Intellindust-AI-Lab/EdgeCrafter/blob/d8752b75c9beaecfcdd0e5cd207bae3b6946ae23/ecdetseg/engine/edgecrafter/modeling.py#L16-L25) 在顶层注册 `backbone`；[ecvit.py:399–419](https://github.com/Intellindust-AI-Lab/EdgeCrafter/blob/d8752b75c9beaecfcdd0e5cd207bae3b6946ae23/ecdetseg/engine/edgecrafter/ecvit.py#L399-L419) 在适配器内分别注册 `backbone` 和 `projector`。所以实际键前缀分别是 `backbone.backbone.` 与 `backbone.projector.`。
3. [官方 X 配置:33–52](https://github.com/Intellindust-AI-Lab/EdgeCrafter/blob/d8752b75c9beaecfcdd0e5cd207bae3b6946ae23/ecdetseg/configs/ecdet/ecdet_x.yml#L33-L52) 的低 LR 正则含 `.*.backbone`，不会命中顶层 `backbone.projector.*`。官方 [yaml_config.py:112–143](https://github.com/Intellindust-AI-Lab/EdgeCrafter/blob/d8752b75c9beaecfcdd0e5cd207bae3b6946ae23/ecdetseg/engine/core/yaml_config.py#L112-L143) 对未包装模型的 `named_parameters` 用 `re.findall` 配组。Projector 卷积去 AdamW 默认组，affine 去非骨干无衰减组，两者 base LR 均 5e-4。这里是官方 X 配置，不是声称找到了另一套上游 O365→COCO 的正式训练回执。
4. Train2000 的部署 `deploy-47cbc0e/train2000.yml` 只覆盖训练数据入口，继承和 Train1400 相同的 `config-overlay-03/ecdet/ecdet_x_tx_1024_mmd_formal.yml` / `ecdet_x_tx_1024_mmd.yml`。MMD 正则用 `.*backbone`，实训的 [分组审计](https://github.com/luqie0106/multimodal-object-detection/blob/8365607/research/ecdet_x/pretrained_init.py#L313-L355) 也按名称包含 backbone 检查。回执两次均为 3 个卷积权重（weight decay 1.25e-4）和 6 个 BN affine（weight decay 0），**9 个可训练张量**，base LR 均 **2.5e-6**；**18 个**是连 9 个 BN buffers 一起算的已加载状态项，不是 18 个可优化张量。LR 按 stage/scheduler 变化，200 倍比较的是基准组率，不是每个实际 update 的跨实验瞬时比。
5. `audit_projector.py` 用部署 YAML 和两个真实回执的各 536 个名称复算，全部一致；紧凑证据 `projector-audit.json` 包含源码、配置与回执身份和新旧项。仓库 [LR 策略](../../../docs/evidence/ecdet_x_20261209/lr_transfer_policy.json) 文字意图是保留主干 LR、其余预训练部分降十倍；把 projector 放在主干组偏离这种结构口径，但与目前落地的名称规则一致。

## 零 GPU 诊断与日后独立臂

现有回执证明 Projector 确实加载预训练并入组，不证明其适配是否不足。主干本身低 LR，保持 pretrained projector 接近原值也可能合理。优化器调用计数、整体 loss/AP 或全局梯度裁剪不能回答这 9 个参数是否欠适配。

若已有权重在 Mac 或训练结束后获准读取，可用 PyTorch CPU `map_location="cpu", mmap=True, weights_only=True`（支持的 zip checkpoint 格式）抽取同名 Projector 和少量预登记的邻接模块张量。初始权重用本次加载器明确读取的官方 payload[`model`]（`pretrained_init.py:86–91`），按回执核对逐张量形状和身份；比较 e10/e30/e50 raw 与初始化的相对 L2、分层 RMS，另报 raw→EMA 差。BN affine 与三种 BN buffer 分报，running mean/variance 不是通过 LR 更新。只触碰选定 tensor，不克隆完整模型，也不在 C4 训练机上做本轮 CPU 权重读。变化小只能说明移动小，不能证明提高该 LR 会涨 AP。

现在不批准独立臂。若后续有部署意义的新证据，且无需挤占 Full/SAM，可另行批准一个 **Projector-only LR** Train1400 臂：将 backbone 分组的匹配前缀改为 `backbone\.(?!projector\.)`，在两组主体的互补前缀排除条件作同样变更，审计函数同步用 `name.startswith("backbone.") and not name.startswith("backbone.projector.")`。真实名称离线复算已证实只移动这 9 个参数到 5e-5（20× 当前、官方的 1/10），weight decay 不变。保持其他组、训练数据、优化器、增强、BF16、crop、EMA 与时钟；从原始 O365→COCO 同起点新训，不续接旧 optimizer，不混入 BN 变更。使用既有 Final50 做历史对照时，保留种子和有效配方对照且披露非同次配对训练，不能用差值排除随机性。GPU 成本按历史约 5.80 h/臂，真实比较需单模统一 H600 与两强池同槽净增，不满足即停止；本轮无训练配置被变更。
