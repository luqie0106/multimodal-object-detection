# 独立 Stage2 部分终态透传复核

此改动没有上线。与 OWL 阶段化独立审查、独立开关，原 Stage2 控制器、Q/G、DC-R、CMGA-R 执行原样保留。

- 原控制器可能只按旧 dispatch.result=COMPLETE 的字符串在重入返回0。v2 包装 **任何退出码都不能直接放行**，要核对原进程退出、原与该次 dispatch 初尾时钟、主正式收据 SHA、锁和进程已清、原始预算及账本。COMPLETE 额外要求原 service/dispatcher 真退出0、全部5组预测及评分文件SHA及评分绑定齐全，否则不显示完整成功。
- PARTIAL 与 ENGINEERING_STOP 仅授信原 primary 资产。不将其它子进程 exit1 解释为已知/无害错误；只说明其它研究端点未核收并不给权。仅明确批准消费该资产的紧邻 K 项允许接续，核对它的固定 control.py、score.py SHA 与实际 FIFO 命令定义 SHA。无上游、错身份或未知安全异常继续默认阻断。
- 严格验证首轮、两次 CPU sidecar 与本次的CPU、GPU、墙钟、磁盘增量精确合计，CPU/墙钟两次取样只允许向前极短尾差（2核最多1.5核秒、墙钟最多0.75秒，并在回执显式记录；不提高累计硬限）。GPU／磁盘仍精确。error为空时phase exit必须为0，不能拿信号退出冒充正常。原 primary 账本与两封存 sidecar 证据的 SHA 均锁定。拒绝 OOM、越预算、CUDA/共享锁未清或外层未知调度异常。
- 安装与撤销仍只改尚未启动的这一项的两条外层 dispatch 命令；原 FIFO 序列/预算/主 worker/训练/生产不动。不得从 OWL 是否启用推断 Stage2 同获授权。操作手须对照包含 qualified_assets 字段的运输回执及原科学收据，不能将 PRIMARY_ONLY 称为 COMPLETE。

测试：python3 -B -m unittest -v test_gate.py test_install_gate.py；线上只读 install_gate.py check 可审查当前编排，不会启用。新包装未从真正式 Stage2 终态跑过（正式队列尚未轮到），真实部分/完整证据有待之后单独验收。
