# H2-DETR-X：Train1400 CPU 准入与后续 GPU 预算

**当前范围：CPU 工程准备。没有 GPU 推理、正式训练、Test1000 读取或 FIFO 修改。**

## 初始化与约束

- [官方检测 model zoo](https://github.com/Intellindust-AI-Lab/H2-DETR/blob/decdc730f7b0a711d5f36fcd1bb0b4713b73b694/README.md) 的 **COCO-only 检测 X**，外部 COCO AP 59.0；不要将未发布的 O365 61.0 或 segmentation 版当成此权重。官方文件 `h2detr_x.pth` 215,074,240 B，SHA256 `131805924e34e666f7262be01dd7b433e58540f00996fe2e7a3d222d7b7f9777`。代码 `decdc730f7b0a711d5f36fcd1bb0b4713b73b694`。不另取 DINOv3/COCO 数据或二次 backbone 权重。项目内保留已封存的 VisDrone-M 资产；本路线不是重复评 M。
- 赛题原文第 7 页（`docs/跨校竞赛说明.pdf`，见 [整理](../../docs/COMPETITION_REQUIREMENTS.md)）明确要求训练/推理离线、仅赛事训练数据、不用 Test1000 训练；没有明文对公开第三方初始化作肯定授权。当前使用公开权重作为离线初始化、只用官方 Train1400 的安排符合项目现行解释；**没有赛事主办方对 H2-X 的单独书面确认**。权重的官方 [H2-DETR License](https://github.com/Intellindust-AI-Lab/H2-DETR/blob/decdc730f7b0a711d5f36fcd1bb0b4713b73b694/LICENSE.md) 允许非商业教育、研究和评测；不将其理解为商业使用授权，第三方素材仍按各自条款。只有得到赛事/权利方相反说明才修正该判断，不误报书面许可。不把权重、数据或输出上传 GitHub。
- 实际 TX 预留环境 `.r45-envs/ltdetr/bin/python` 有 Torch 2.7.1+cu128（官方 >=2.6）、torchvision 0.22.1、SciPy、pycocotools、PyYAML、OpenCV headless；复用旧 H2-M 入口**显式 SciPy** matcher。未安装的 CUDA LAP、tabulate 不在本入口依赖路径内，不补装也不切到另一个 Python。
- [Kiro R27/h2probe](https://github.com/LouisLu010/multimodal-object-detection/tree/9d5a68e08282ea3ad36332294c992405b3808900/research/kiro/h2probe) 是独立 CPU 合成对照，X 53.50M、818/831 迁移、FP32 b2 15.14s/RSS 8.35GB；它不是 MMD 数据、BF16 或 5050 实测。旧 H2-M 真测仅作同框架对照：23,842 更新/34.06 轮，峰值 reserved 3.17GiB；H600 单模 41.25182%，独立 ×2 双池 −0.16562/−0.08316 pp、C3 换槽 −0.37978/−0.29123 pp，不能证明 X 也会同向。

## 可执行 CPU 入口

在天选已有 X 准备目录下复用封存的 M 训练实现，不修改旧包或 GPU 服务：

```bash
cd ~/projects/mmd
P=runs/research/astra-h2detr-x-prep-20261219a
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 \
  .r45-envs/ltdetr/bin/python "$P/preflight-v2.py" \
  --prep runs/research/astra-h2detr-prep-20261217a \
  --weights "$P/h2detr_x.pth" --micro 1 --output "$P/cpu-new.json"
```

入口校验实际源代码和公开 checkpoint，再经原 `fit.make/batch/exact_step` 使用真实 Train1400 两图完成 1024²、12 类、300 queries、DN、SciPy matcher、原生定位损失、FP32 反向与 AdamW 一次真实更新。仅重置 11 个分类/DN 张量和 2 个分辨率几何缓存。CPU micro1 为两次累积，不代表已测 GPU b2。TX 先通过 [文件与依赖核验](verify-receipt.json)，随后通过 [真实 Train1400 CPU 回执](cpu-receipt.json)：53,497,658 参数，官权 818/831 张量保留；有效 b2（micro1×2），FP32 loss **43.5288868**、clip 前梯度范数 **2075.3877**，543 个 AdamW 状态，backbone、encoder、新分类头均实际更新。52.07 核秒，服务墙钟 53.59 秒，cgroup 峰值约 4.2 GiB、swap 0；进程峰值 RSS 4,886,417,408 B 是另一统计口径。服务退出 0，CPU cgroup 与重放锁已释放；CUDA 未初始化。**此为一次 CPU 更新，不是 BF16/GPU 通过，也未持久化 CPU 临时训练状态或实测冷恢复**。后续复用已封权重且无需重跑此 CPU 单步。

## 等 GPU 调度授权：先准入，再定训练剂量

1. **准入：申请 GPU 硬限 8 分钟**（包含锁内加载、失败尝试及保存），真实 Train1400 1024²，首选 micro2/accum1，有效 b2，CUDA BF16 前向、FP32 criterion/matcher。预算目标 64–200 真更新；短热身后报告实际 s/update、CUDA allocated/reserved/驱动峰值、SciPy 开销，校验至少一轮完整状态写入/独立冷读。仅真 CUDA OOM 优先尝试 micro1/accum2（如需再加原 `train.use_checkpoint`），不降分辨率，累计预算不变；reserved 约 5.5 GiB 仅 Kiro 估计，不是实测/拒绝门。RAM 预提 8GiB/零 swap，磁盘至少 3GiB；守住现有宿主 PSI、真实 GPU 锁和 cgroup 资源。
2. **连续训练**：建议先到 E10（7,000 次**累计**有效更新，已准入的有效更新只在同配置且完整状态一致时沿用），而非承诺 50 轮。先以 0.45–0.80 秒/update 的规划区间准备：E10 约 53–93 GPU 分钟、E50（35,000 更新）约 4.4–7.8h，未含评价；Kiro 55 分钟/4.5h 位于乐观端。用准入稳态实测替换区间再申请。1024²/flip、有效 b2、seed46 复用 M 训练适配；沿用 X 的 2.5e-6 backbone、1e-4 其他主体、3e-4 新头、原 FP32 loss/clip 0.1/typed EMA；不把这叫作 Kiro 的 ECDet-X Mosaic50 原配方。首次调度前冻结计划总步数、200 步 warmup 后 cosine 到基准 LR 0.2×，避免 E10 按一条 LR 跑完再误重启另一条 LR。按实际预算和有效结果决定是否扩到 E50，绝不预占 B/L。
3. 绑定原 `v2-ema/fit.py` 的实际训练步、原 `train.ema_tick` 对整数/布尔 copy 的修复、原 GPU 锁和队列部署习惯。**原 M 的 120 分钟多型号启动器不能直接重放**：它会尝试 M/X/L 并沿用旧授权，且旧训练仅滚动 EMA。批准后生成 X-only 有界监督入口，EMA 导出与训练分离；连续训练前在真入口确认模型、EMA、AdamW、LR、RNG、采样游标能独立冷读并保留滚动完整断点。当前没有挂载/启用这个 GPU release。
4. **评价预算另计**：每个预定端点一次 H600 全量导出，粗估 3–6 GPU 分钟，上限先申请 8；参考实测再定。复用旧 M 的 `astra-h2detr-h600-prep-20261218a/h2_h600.py` **H600 专用**生产/评分路径，仅替换冻结 X 身份与端点，复用 [模型构建函数](../h2detr_production/native.py) 的 X 支持；不要直接运行该文件的 Test1000 export。单模保持 NMS70、Top100 与统一 AP50–95，S0 双池后段保持原 NMS90；封存候选后 CPU 复用固定双池 REF/独立增流/同槽对照并报告所有差异，不用 AP75 或双池 ≥0.1 pp 当新准入。没有 Test1000 预读或参数扫描；生产必须另获调度授权。
