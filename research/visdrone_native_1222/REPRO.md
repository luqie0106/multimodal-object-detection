研究资产在天选已批准的 NVMe：`~/.local/share/mmd-q-ssd-20261221/dot-visdrone-native-1222`。数据集、候选和模型均未上传；不要在已封存目录重跑。

1. 官方代码固定 PaddleDetection `b25522a0`。acquire.py 给出代码包、两个官方 pdparams、CPU wheel 来源；代码放至获准研究目录 `official/`，保持上游 ppdet/ 和 configs/ 路径。verify_source.py 核对实际调用的实现和配置 Git blob。故障现场曾因跨网缓慢将同一官方 Paddle wheel 和源码经 Mac 中转，未改任何算子。预训练状态用 donor_audit.py 独立验读。
2. 真解释器是天选现有 fusion，下游训练及其它进程不需要也看不到这些选择性的 CPU 依赖。`prepare_vendor.py` 从官方 PyPI 下载并校验；wheel 留在 NVMe，单次进程私有执行库解压至用户持有的 tmpfs `/tmp/mmd-visdrone-cpu-v1`。未安装到 fusion，未更改 torch/numpy 等共享版本。PaddleDetection 的 Registry 使用真实官方实现，仅避免通过包的顶层导入其它无关架构和训练器。官方 backbone、neck、head、预训练张量和解码均实际调用。
3. 在天选 MMD 项目根目录执行 launch.sh；`--first` 完成两套实际前向，独立进程不用 Paddle 从首图原始输出重建 V/C/VR。完整 CPU 任务原名 native_runtime3.py，对应分支 native.py；复用首图，不重复前向。正式 96 张盲出完成并锁定散列后才读取标签。score.py 使用原 E05 12 类 mAP；independent.py 独立检查盲导出与实数聚合。opportunities.py 只读候选，追踪未进入 Top100 的机会。
4. 如需复查无需重新推理，在 fusion CPU E05 环境依次读 score.py、independent.py、opportunities.py 并使用隔离输出；官方权重、融合正式分数、训练队列和生产母体都没有被本研究改写。上游 COCO 有旧版本非网络状态的两份固定网格附加量，当前官方构造在 640 分辨率从实形状生成；原生 stride 精确相等，中心差最大 0.0079041 特征格。本实验对两臂采用相同 640 eval 网格，未冒称两版 Paddle 的旧输出逐位相同。

H600 新阶段：在同目录以 `native_runtime3.py` 保存本分支 `native.py` 的逐字副本（实机 SHA 687c59f0686648e98213038994b7c4062282d463ed87788a1fd059db37b7ea26）；运行 `bash run_h600.sh` 用两个低优先单核进程分别盲出互斥的 300 图，不复跑 B96、不启用 CUDA。尾部 CPU 评分遵守既有真实回放锁。评估协议与已验收的 Objects365 单视图追加一致，母体各流视图原封。独立进程重建 H600 首图，600 张的每臂 Top300 封存先于融合评分。

首次共享回放要求实际核心 6，按原入口恢复；回放封存后指标汇总代码一处局部变量 w 遮蔽标准 bootstrap 权重，异常前已有 6 份完整 NPZ。resume_metrics.sh 对 9 份不可变 noGT、原生来源及历史数据身份逐一验哈希后，只打开纯 E05 评分；它不加载、不仿真、不绕过任何共享回放实现。其余三份补齐后 h600_verify.py、h600_absolute.py、h600_common.py 从独立进程读取数组做二次核验。先前重进完整回放入口的等待进程在仍处于内核锁等待、未运行前定向停止，未释放或修改他人锁。已封候选不要重推。
