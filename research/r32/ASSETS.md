# R32-L 资产与复核

天选 `~/projects/mmd/runs/research/r32-lattice-20261216a/`。只读 B700 的原生标签元数据与旧 W0 输出，[输入校验](evidence/a/identity.json) · [新增大表 SHA256 和字节数](evidence/a/assets.txt) · [服务记录](evidence/a/service.txt) · [实现](r32.py) · [冻结协议](PROTOCOL.md)。不含生产候选。所有大数组均为独立研究目录资产。

* `grid.npz`：原图尺寸、GT 所属图号、四边至整数的绝对距离（px）、是否满足 .02 px。只用于 L0。无图像像素、无从标签估计的相位。
* `projections.npz`：原 B700 图像顺序、原席位共同安全掩码、像素位移、符号负对照、W0/L/M/D 归一 XYXY 坐标；所有臂复用 W0 原分与类别。
* `matches.npz`：原 5,296 GT×十档的各臂消费席号，−1 为未命中。`AP.npz`：臂顺序、原 12 类 × 606 次 × 原十档正式值，以及每臂全量精度包络。606 次为全量、600 次冻结场景配对、五个场景折。
* [执行入口](dispatch.sh) 只可用于后续获得授权的复核。服务固定 [隔离和退让](run.sh)，`active/exited` 是一次性成功退出后保留回执状态。
