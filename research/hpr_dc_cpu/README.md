# HPR-DC：真实检测入口的 CPU 工程回执

**实验尚未启动。** 下述为 CPU 合成验证，不是训练、mAP 结果、正式权重准入或性能承诺。没有连接天选、占用 GPU、访问 H600/Test1000 或改队列。

## 实现
以 [DEIMv2 固定源码 f005f50](https://github.com/Intellindust-AI-Lab/DEIMv2/tree/f005f50ce565e63f6c298feccb51901a98c3d035) 的 X 配置为入口。保留原生 query、deformable attention、FDR 与分类；在第六层的输出、原分类/FDR 头之前对 300 个正常 query 注入零初始化残差。DN 用原生前缀，不读取 GT 构造区域。尺度根据前一层的归一化 proposal 尺寸固定选择；对同一份编码特征用 7×7 ROIAlign（aligned、每格 2×2 采样），由 query 产生 256→64→256 动态核，保留 49 格的位置顺序。对照仅将同一 ROI 的均值广播回 49 格，其余容量、候选、参数初始化、监督全相同。独立辅助头使用原生 matcher + MAL、L1、GIoU；原生 deployment 不导出该头。每臂 11,703,696 个可训练参数，母体全冻结及冻结 BN。

与原 query/deformable 相比，并非新模态或新像素，只是从同一编码图额外读取按框均匀铺开的区域特征，补充原稀疏学习采样；均值对照检验格间布局是否有额外作用。源自 [HPR MIT 实现](https://github.com/ZhaoJingjing713/HPR)；[补充表 2/3](https://openaccess.thecvf.com/content/CVPR2024/supplemental/Zhao_Hybrid_Proposal_Refiner_CVPR_2024_supplemental.pdf#page=1) 同设置 47.8→48.9 AP（只加动态卷积），不是单层冻结 C3 的收益估计。本代码不复制外部预训练资产。

## 核收
CPU Torch 2.7.1+CPU / torchvision 0.22.1+CPU，2 张 128² 随机合成图、12 类、0 个优化更新。母体/两臂零残差分类和框逐值一致，训练含 DN 一致；开启非零合成残差确实改变正式 FDR 框、分类及原生 postprocessor 输出，DN 仍一致。两臂真实损失对注入权重的梯度范数为 0.36737/0.36745；对实际 ROIAlign P3 特征输入为 0.23251/0.11038；ROI 格间梯度最大偏差 0.01121 / 1.75e−10。合成真实前向只走 P3；另用三个尺寸及常量特征图核验 P3/P4/P5 的分配。成功段约 15.76s、峰值 RSS 1,095.19 MiB。此前合成夹具首次误用未载权重时的 NaN QKV 掩码及全零 FDR 尾权重，现在仅在合成夹具补齐；不修改正式母权重。未测试 TensorRT/ONNX，所测部署为原生 PyTorch `deploy()`。

## 下一步需审批
母体 R38-C3 Final100 EMA（SHA256 `cb8e887c7579c86ac440701591efd98abe182de867f286fae692eb06d43841be`）。拟空间臂与均值臂各 700 个成功更新，1024、batch 2、短训累积 1，配对同 seed/增强/次序/优化器；正式数据入口复用仓库训练器，仍待本地 strict-load 与首批实测。复用旧母体候选；若授权，冻结后同槽位对两个成熟池做总体 mAP50–95 评价（同一 H600 不是两次独立确认），仅见空间臂优于均值臂及母体才有继续价值。Train1400 内样本不能冒充独立验证。申请 GPU/CPU/墙钟硬限 35 分钟 / 60 核分钟 / 55 分钟，含首批 20 步、两臂及导出。若真实身份、非零梯度、显存或耗时外推不合格即停止；没有释放预算、没有排队。8 GiB 实际可运行性仍未知。

## 复现
使用上述固定提交的原生依赖和 CPU torch/torchvision。设置 `CUDA_VISIBLE_DEVICES=`、`OMP_NUM_THREADS=1`，将上游 checkout 加入 PYTHONPATH，运行 `python -B smoke.py /path/to/deimv2_checkout`。不需要模型或数据。原始输出见 [CPU_SMOKE.stdout](CPU_SMOKE.stdout)。
