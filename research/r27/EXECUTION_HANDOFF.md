# R27 首次执行交接 · 历史状态

> 此页记录最初的阻塞；正式执行后来已完成，见 [终点报告](RESULT.md)。下方是历史接续命令，**不要重跑**。

冻结设计 `7307957e6990f30ee3f43e2286dfc2661758f95a`；修正版执行源码 `667de6e7568ae19ba97a6716e9631130e9235ce0`。只做静态语法/格式检查；没有 R27 实测数据、D0 结果或机制裁决。首次服务启动耗用计入总限额。

- 首次服务 `mmd-r27-signed-residual-20261216.service`，启动回执 2026-12-16 12:17:40 北京时间，InvocationID `14ec3e72adbd426db573053a82aa7e7e`，退出 1，实耗 **0.018548 核秒**、主存峰值 **3,624,960 B**。天选用户 systemd 的这一层没有 cpuset 控制器文件，记录 `cpuset.cpus.effective` 时提前退出。未生成 `attempted` 或启动 Python，不存在可继续半途的拟合或评分。这是工程预检查失败，不是实验阴性。
- 已在天选 `~/projects/mmd/runs/research/r27-signed-residual-20261216b/` 落地修正版及 `attempt-a-terminal.txt`。修正版保留 AllowedCPUs，启动时用 taskset 明确绑定 CPU 6 并核对进程亲和；6 的同物理核线程是 14，与 CF-MRC 的 0–1 及其同胞互斥。单线程、一核预算、nice 19、idle I/O、3 GiB/禁 swap/禁 GPU、30 分钟墙钟保护、CPU 上限预留已消耗和停机余量。持续检查压力及原训练同臂的轮时异常，触发停止，不自行重试。
- 最近可达时，CF-MRC active，allowed 0–1，同臂 23–24 轮间约 122 秒；可用 RAM 约 10 GiB，内存和 I/O 的近十秒压力接近 0。确认完成部署后，随后两次拨号均在 **TCP 建连阶段**超时，未进入远端 shell，未发送第二次 systemd 启动命令。旧样本不能代替重连后的资源核对。
- 恢复时先检查 `mmd-r27-signed-residual-20261216b.service` 和目录下 `attempted`，保证不重复。仅当 CF-MRC 并行资源满足要求时按下面命令接续，脚本重新核对核心、RAM 和压力。若资源有争用就等训练释放，不改冻结协议。

```bash
cd ~/projects/mmd
d="$PWD/runs/research/r27-signed-residual-20261216b"
unit=mmd-r27-signed-residual-20261216b.service
systemctl --user show "$unit" -p ActiveState -p InvocationID
# 只在没有已载入/运行的正式服务且未留下 attempted 时执行
test ! -e "$d/attempted" || exit 1
printf '%s\n' 667de6e7568ae19ba97a6716e9631130e9235ce0 > "$d/SOURCE"
systemd-run --user --unit="$unit" --working-directory="$PWD" \
  -p AllowedCPUs=6 -p CPUQuota=100% -p MemoryAccounting=yes \
  -p MemoryMax=3G -p MemorySwapMax=0 -p Nice=19 -p IOSchedulingClass=idle \
  -p RuntimeMaxSec=1800 -p TimeoutStopSec=3s -p Restart=no -p UMask=0077 \
  /usr/bin/taskset -c 6 /bin/bash "$d/run.sh"
systemctl --user show "$unit" -p ActiveState -p SubState -p MainPID -p InvocationID
```

正式结果仅以服务真实退出、`receipt.txt`、`result.json` 与其资产索引为准；`direction.json` 或 `partial_scores.json` 不代表 D1/D2 已完成。若成功，归档 D0、九臂 D1、风险账本、科学裁决与资产 SHA，原始逐行结果只留天选。
