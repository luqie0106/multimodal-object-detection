研究资产在天选已批准的 NVMe：`~/.local/share/mmd-q-ssd-20261221/dot-visdrone-native-1222`。数据集、候选和模型均未上传；不要在已封存目录重跑。

1. 官方代码固定 PaddleDetection `b25522a0`。acquire.py 给出代码包、两个官方 pdparams、CPU wheel 来源；代码放至获准研究目录 `official/`，保持上游 ppdet/ 和 configs/ 路径。verify_source.py 核对实际调用的实现和配置 Git blob。故障现场曾因跨网缓慢将同一官方 Paddle wheel 和源码经 Mac 中转，未改任何算子。预训练状态用 donor_audit.py 独立验读。
2. 真解释器是天选现有 fusion，下游训练及其它进程不需要也看不到这些选择性的 CPU 依赖。`prepare_vendor.py` 从官方 PyPI 下载并校验；wheel 留在 NVMe，单次进程私有执行库解压至用户持有的 tmpfs `/tmp/mmd-visdrone-cpu-v1`。未安装到 fusion，未更改 torch/numpy 等共享版本。PaddleDetection 的 Registry 使用真实官方实现，仅避免通过包的顶层导入其它无关架构和训练器。官方 backbone、neck、head、预训练张量和解码均实际调用。
3. 在天选 MMD 项目根目录执行 launch.sh；`--first` 完成两套实际前向，独立进程不用 Paddle 从首图原始输出重建 V/C/VR。完整 CPU 任务原名 native_runtime3.py，对应分支 native.py；复用首图，不重复前向。正式 96 张盲出完成并锁定散列后才读取标签。score.py 使用原 E05 12 类 mAP；independent.py 独立检查盲导出与实数聚合。opportunities.py 只读候选，追踪未进入 Top100 的机会。
4. 如需复查无需重新推理，在 fusion CPU E05 环境依次读 score.py、independent.py、opportunities.py 并使用隔离输出；官方权重、融合正式分数、训练队列和生产母体都没有被本研究改写。上游 COCO 有旧版本非网络状态的两份固定网格附加量，当前官方构造在 640 分辨率从实形状生成；原生 stride 精确相等，中心差最大 0.0079041 特征格。本实验对两臂采用相同 640 eval 网格，未冒称两版 Paddle 的旧输出逐位相同。
