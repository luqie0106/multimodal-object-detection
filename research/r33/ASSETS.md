# R33-X 资产索引

天选 `~/projects/mmd/runs/research/r33-transfer-20261216a/`。所有大表仅在独立目录持久化；[输入哈希](evidence/a/identity.json)、[大表 SHA256 和大小](evidence/a/assets.txt)、[执行代码](r33.py)、[接管入口](dispatch.sh)、[资源守护](run.sh)、[服务回执](evidence/a/service.txt)。不运行检测器；不生成可提交文件。真值行动及配对仅供研究，不能用于部署。

* `pairs.npz`：原 W0 的图号、类别、原分、折，按图的场景和尺寸，原行号上的锚点、所有（靶，见证）记录、分格和配对。`paired[p,side,role]` 的 side 为跨场景对的两侧，role 0 为靶、1 为见证；`cell` 为（折、宽、高、靶类、见证类）。每席对应 `coords.npz` 中图序的每图连续 100 行。
* `transfer.npz`：每对的靶与见证行、格、各格动作直方图，SAME/CROSS 动作码、两侧原始八动作的平滑 U 及十档 Z、四个锚都 .50 命中的描述掩码、场景对重采权重。动作 0–7 = x 后 y，各 T+、T−、S+、S−；8 为不动。原始响应读取 [R30-P 资产](../r30/ASSETS.md)。
* `coords.npz` 为 B700 冻结图顺序与三臂全部原位归一 XYXY，`matches.npz` 为三臂每个 GT×十档的消费行，−1 未匹配。`AP.npz` 含臂顺序、各臂 12 类×606 重采×十档 AP（百分制）及全量 101 点精度包络；606 = 全量、600 场景重采样、五个原场景折。AP 区间条件于已实现配对，非独立确认。
