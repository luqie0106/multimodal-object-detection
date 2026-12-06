# TX-Monitor：天选独立监控

PowerShell 7 + Windows 计划任务，无第三方依赖。正式运行目录为
`C:\ProgramData\TX-Monitor`；运行时完全不依赖源码仓库或 SSH 会话。
本目录保存可复制部署的源码。Windows 的三个 `.ps1` 与 Cloudflare 的 `worker.mjs`
分别部署；`C:\ProgramData\TX-Monitor` 是采集客户端，不是 Worker 服务端。

## 组成与配置

- `monitor.ps1`：HTTPS、计划任务、Windows DPAPI、频率限制和有界日志。
- `collector.ps1`：通用 `nvidia-smi` 采样、有限文件读取、上传字段白名单。
- `mmd.ps1`：可选 MMD 运行契约只读解析；不导入训练代码。
- `worker.mjs`：现有 Cloudflare Worker 的 `/status` 和 `/summary`，使用原有
  `MONITOR_KV`、`READ_TOKEN`、`WRITE_TOKEN` 绑定，不增加服务、数据库或命令接口。

正式配置文件 `C:\ProgramData\TX-Monitor\config.json`：

```json
{
  "project_dir": "C:/Users/96451/projects/mmd",
  "adapter": "mmd",
  "http_proxy": "http://127.0.0.1:18797"
}
```

管理员可直接编辑此文件，下次采样生效。GPU-only 模式使用
`{"project_dir": "", "adapter": "none"}`。配置缺失、项目目录不存在或适配器读取失败时，
任务状态为 `unknown`，GPU 采样和上传继续，上传白名单内的固定原因码。
遵循下述 MMD 运行契约的后续实验无需改采集器；没有插件装载机制。

`http_proxy` 是监控进程的显式 HTTP 代理，不修改系统代理；不配置时沿用原 HTTP 行为。
天选已部署专用 Xray 出口，见下方说明。修改配置时保留其他字段和 DPAPI 凭据。

## 安装和操作

以下命令在**天选管理员 PowerShell 7**执行。初次安装：

```powershell
pwsh -NoProfile -File C:\Users\96451\projects\mmd\tools\tx_monitor\monitor.ps1 -Mode Install -ProjectDir C:/Users/96451/projects/mmd -Adapter mmd
```

安装会复制三个运行脚本、创建受限目录、注册并立即启动 `TX-Monitor`。
省略 `-ProjectDir` 和 `-Adapter` 则安装 GPU-only 监控。
重复安装会明确拒绝，避免覆盖正在执行的实例。

安全录入 WRITE_TOKEN（隐藏输入，无命令行明文参数）：

```powershell
pwsh -NoProfile -File C:\ProgramData\TX-Monitor\monitor.ps1 -Mode SetToken
```

使用 Windows DPAPI `LocalMachine` 加密；目录关闭权限继承，仅 SYSTEM 和
Administrators 可访问。这样 SYSTEM 服务身份可在开机未登录时解密，不需保存用户密码。
密钥不进入源码、日志、报告或进程参数。此命令不读取 READ_TOKEN；录入后自动启动监控。
轮换写入密钥使用同一命令。

```powershell
# 启用并立即触发一次采样/上报（受频率限制）
pwsh -NoProfile -File C:\ProgramData\TX-Monitor\monitor.ps1 -Mode Start

# 查看计划任务、本地样本、最近上传结果；不会显示密钥
pwsh -NoProfile -File C:\ProgramData\TX-Monitor\monitor.ps1 -Mode Status

# 只采样、不上传；默认读取正式配置
pwsh -NoProfile -File C:\ProgramData\TX-Monitor\monitor.ps1 -Mode Collect

# GPU-only 临时采样，不修改正式配置
pwsh -NoProfile -File C:\ProgramData\TX-Monitor\monitor.ps1 -Mode Collect -ProjectDir '' -Adapter none

# 停止并禁用监控，避免下个触发器再次启动
pwsh -NoProfile -File C:\ProgramData\TX-Monitor\monitor.ps1 -Mode Stop

# 删除监控任务、运行目录、凭据和本地记录
pwsh -NoProfile -File C:\ProgramData\TX-Monitor\monitor.ps1 -Mode Uninstall
```

状态 `Ready` 是正常状态：每次短暂采样完成后进程退出，不是常驻服务。
`last_cycle.result=uploaded` 且 `http_status` 为 2xx 表示成功。
`token_missing` / 退出码 2 表示等待录入密钥；`upload_failed`、`http_failed` / 3
表示该周期失败；0 表示成功或受限跳过；1 表示本地运行异常。

## 数据与安全边界

每次 HTTPS POST `/status` 只发送 `collector.ps1` 中的遥测白名单。
本地 `sample.json` 与上传采用同一字段集合；不能确认的值为 **null**。
Worker 在写入及公开读取时再次做类型、范围与字段过滤。完整字段定义见
[`worker.mjs`](worker.mjs)，主要约定：

| 字段 | 口径 |
|---|---|
| `task_name`, `experiment`, `attempt` | 计划任务 action 与活动 launcher/attempt 匹配；实验名来自运行根 basename |
| `status`, `stage`, `reason`, `exit_code` | 活动进程、阶段日志、持久退出记录；unknown 不猜测 |
| `completed_epochs`, `epoch`, `iteration`, `iterations_per_epoch` | 完整 JSON 的 epoch 与一基日志索引；不是采样瞬间的精确 batch |
| `start_epoch`, `total_epochs`, `progress_percent`, `progress_basis` | 日程起点一基、终点；完整轮次加最近日志中的 iteration 比例 |
| `loss`, `loss_basis` | 最近日志中**当前 epoch 的累计均值**，不是单 batch，也不是日志前面的滑动窗口值 |
| `last_epoch_loss`, `last_epoch_loss_basis`, `last_epoch_seconds` | 最近完整 epoch 的均值、测量耗时，与当前 loss 分开 |
| `optimizer_steps`, `amp_skips`, `ema_updates`, `boundary_attempts` | **截至 `counters_epoch` 的累计值**，不从 iteration 推算实时更新 |
| `amp_skip_ratio`, `counters_basis` | 跳步 / 累积边界尝试数，0–1；旧框架无显式跳步计数则 null，不用 EMA 差值猜测 |
| `gpu_util`, `gpu_temp`, `vram_used_mb`, `vram_total_mb`, `gpu_power_w` | 设备0整机 % / °C / MiB / W；`gpu_scope=host_device_0`，`gpu_task_attribution=unknown`，不冒称该任务独占用量 |
| `eta_minutes`, `estimated_finish_at`, `eta_basis`, `eta_samples`, `eta_epoch_seconds`, `eta_stability` | 最近最多3个完整 epoch 的平均时间 × 剩余轮数；UTC训练预计结束时间 |
| `scores_map50_95`, `scores_basis`, `native_ap` | 当前评分 attempt 的 mAP50–95，0–1；原生实时验证 AP（如有）单列，不混用 |
| `sampled_at`, `received_at` | Windows 采集UTC / Worker服务器接收UTC；客户端不能覆盖后者 |
| `progress_at`, `last_epoch_at` | 对应日志/完整记录最后写入UTC；另有 `*_age_seconds` |
| `freshness`, `freshness_basis`, `sample_age_seconds`, `received_age_seconds` | Worker GET 时计算，不由客户端填入 |

采样或接收超过15分钟，公开状态为 `stale`，身份、GPU、loss、进度、ETA和计数
全部置 null，仅保留时间/新鲜度诊断。采样新鲜但日志过期时，只保留明确标注的完整
epoch 记录，实时 iteration/loss/ETA 为 null。旧客户端没有 sampled_at 时明确标为
`receipt_time_only`。KV 仍保留24小时，每次 GET 的 KV 缓存最多60秒，响应 `no-store`。

不上传原始日志、request、命令行、路径、网络信息、PID或凭据。每次 UTF-8 JSON
强制不超过8192字节；服务端保持 `/status` GET/POST 分离 READ/WRITE_TOKEN 认证，
`/summary` 仅允许 GET。

GPU 查询指定设备 0、超时 10 秒，不加载 CUDA。HTTP 超时 20 秒，禁止自动重定向，
仅发一次请求；不记录响应正文、异常正文、认证头或训练日志。

## 调度、容量与隔离

- SYSTEM / ServiceAccount 身份；开机触发 + 每 5 分钟触发，安装时立即采样。
- 任务名为 `TX-Monitor`，不匹配训练执行器的 `MMD*` 资源检查。
- 无 Python 监控进程；不取得训练 GPU 互斥锁，不调用训练 Job Object 管理代码。
- `MultipleInstances=IgnoreNew` 加独立排他文件锁，防止手动与计划任务重叠。
- 上传前持久化 5 分钟 UTC 时间槽，同时限制相邻尝试至少 295 秒，避免时间槽边界
  重启导致紧密重试。全天正常约 288 次，任意连续 24 小时最多约 289 个时间槽。
- 失败不重试、不排队、不补发；下一正常周期重新采样最新状态。
- 日志 `monitor.log` 达 128 KiB 时轮换到 `monitor.log.1`，只保留一份备份。
  样本、当前来源、周期结果和限频状态均覆盖保存；`exit_code.txt` 保存最近周期退出码。
- 每次计划任务最长 2 分钟；允许运行于电池供电，不修改电脑电源策略。

## MMD 状态依据

1. 以项目路径内实际 `-File ... -Mode Run -Attempt ...` 执行器进程和后代 Python 为活动证据；
    忽略 SSH 命令包装器、`Get-Content -Wait` 和 `-Mode Wait`。
2. 有界枚举 `runs/ops/*` 的**一层目录**（最多256个），只探测进程指定的
   `attempts/<attempt>/request.json` / `stages/<attempt>/request.json`，校验请求内 attempt
   及 `current_attempt.txt`（如有）一致。任务名来自计划任务 action 的同路径/同 attempt
   匹配，不由 R 编号推导。重复身份、多活动任务、无归属Python返回 unknown。
3. 阶段只枚举该 attempt 的一层子目录（最多64个）；必须同时有 stdout.log/stderr.log，
   且无 exit_code.txt 才算活动阶段。probe 输出目录不会被误认。多个未结束阶段为 unknown；
   `current_stage.txt` 若存在必须不冲突。`epoch1`、`epoch2`、`fit`、`train`、`smoke`
   映射 training；export/collect/inference 映射 inference；score/evaluate/live/检查阶段
   映射 evaluating。smoke 不计入正式 epoch；阶段转换为 running。
4. 只在所选任务的持久退出码存在且无活动执行器冲突时报告 `completed` / `failed`；
   证据缺失、冲突或无归属 Python 为 `unknown`。无任务为 `idle`；超过 24 小时的
   已结束记录不再作为当前完成/失败状态。
5. 无活动进程时仅检查一层运行根的 current pointer、上次观察的 stage attempt；按请求
   时间选最近一项，不因旧任务刚写 exit 而覆盖新请求。Running/Queued计划任务却缺少
   launcher 时先返回unknown。仅旧无attempt串行控制器保留隔离的兼容函数。
6. 终点来自 `train/provenance.json` 的 `identity.recipe.epochs`；旧尾段来自
   `train/restore-NNN.json` 的 epoch 和 identity.recipe.endpoint_epoch。如现有元数据不含
   这些信息，可在新请求中添加最小声明（**不是每个任务都必需**）：

   ```json
   {"monitor":{"schema":"tx-monitor-v1","start_epoch":0,"total_epochs":100}}
   ```

   此处 start_epoch 是已完成的零基起点，公开 start_epoch 则为1。R38利用原有provenance，
   不增加或改写其 request、训练资产。保留 R33 94–100 尾段和 R34 全100轮。
7. 每轮最多读取32 KiB所选阶段stdout尾部、3个最多64 KiB epoch JSON、少量有界元数据。
   `train/epoch-NNN.json` 必须与文件epoch一致；共享train目录的记录必须在本attempt请求
   之后写入，或由本attempt新写的restore.json确认。旧任务数据不能填充新attempt。
   不读checkpoint，不递归扫描日志，不导入torch。DEIM零基Epoch/Iteration转为一基。
8. ETA **一个完整 epoch 即可估算**，不足3个标 `unstable_small_sample`；仅计训练，不含
   后续导出/评分，也不补猜checkpoint持久化/启动开销。不同增强阶段吞吐变化会影响精度。
   日志里的 `eta` 是当前epoch剩余时间，不能当总ETA。Worker按固定预计完成时间更新
   剩余分钟数，不在每次GET时延后完成时间。
9. 评分只从所选attempt的成功score阶段及其report取值，最多1 MiB/16个结果名；老式单目录
   report须晚于本attempt请求。不回填历史最佳。无法读取或确认则null。
10. 已核查 `live.json`：R33 中是一次性评估产物，R18 中是上游准入快照，均不当通用心跳。
   `stderr` 中的历史错误也不替代执行器退出码。

项目内未遵循attempt契约的未知执行器返回unknown；未定义阶段保持running，具体训练
字段无可靠依据时null。现有DEIM日志和epoch契约之外的任意框架不做推断。

## 安全验收

```powershell
pwsh -NoProfile -NonInteractive -File C:\Users\96451\projects\mmd\tests\test_tx_monitor_windows.ps1
pwsh -NoProfile -NonInteractive -File C:\Users\96451\projects\mmd\tests\test_tx_monitor_contract.ps1
node --test tests/test_tx_monitor_worker.mjs
Invoke-RestMethod https://tx-monitor.luchenrui007.workers.dev/summary
```

测试使用临时目录、合成凭据和关闭的本机端口验证失败/限频/锁/日志轮换，
不读取正式凭据、不写 Cloudflare、不操作训练任务。
上线记录见 `docs/TX_MONITOR_DEPLOYMENT.md`。

真实运行资产可用 `tests/test_tx_monitor_replay.ps1 -Repo <repo> -Experiment <run-name>
-Attempt <attempt>` 只读复制到临时夹具回放epoch1/epoch2/fit；夹具mtime为回放时间，
不将它冒称历史在线采样。未发生的阶段使用合成测试，不能为验收触发训练。

更新客户端：先将三个脚本暂存到监控目录，跑隔离测试；取得原 `instance.lock` 后备份、
原子替换脚本，释放锁。短任务下次自然周期加载新代码，无需重启训练或改计划任务。
手动Start仍受295秒/5分钟时间槽限制。Worker在现有Cloudflare编辑器部署 `worker.mjs`
全文并保留原绑定；最后必须访问上述实际公开URL核验。

## 专用网络出口

Linux 采集器 `linux.py` 使用 `~/.config/tx-monitor/config.json`。
`unit_scope` 可选 `user`（默认，兼容旧配置）或 `system`，明确选择 systemd 管理器；
查询失败或单元未加载时报告 `unknown`，不推断为空闲。当前 NVMe 配置为：

```json
{
  "run_dir": "/mnt/mmdtraining/r45-large-1616-01",
  "unit": "mmd-r45-nvme.service",
  "unit_scope": "system",
  "http_proxy": "http://127.0.0.1:18797"
}
```

Linux 独立用户服务 `tx-monitor-xray.service` 随已启用 linger 的用户管理器开机启动，
使用 `~/.local/share/tx-monitor-xray/xray` 和 `~/.config/tx-monitor-xray/config.json`。
配置直接复制 Windows 原 JSON，保持精确域名白名单；凭据文件权限为 0600。
Linux 版本固定为原 Windows 已核验的 v25.3.6 对应版本，归档按官方 `.dgst` 校验，
并通过 Linux 配置测试及实际网络测试。采样器仍由原五分钟 timer 调用。
上传显式发送 `User-Agent: TX-Monitor/1.0`，避免默认 Python UA 被 Cloudflare
以 403 / error 1010 拒绝；不改变认证方式或上传字段。

正式目录 `C:\ProgramData\TX-Monitor-Xray`，SYSTEM 计划任务 `TX-Monitor-Xray`。
独立 Xray Core 客户端通过已有 VPS 的 VLESS + REALITY 出口访问 Worker。
只监听 `127.0.0.1:18797`，HTTP CONNECT 仅允许精确域名
`tx-monitor.luchenrui007.workers.dev` 的 TCP 443；其他域名、子域、IP、端口默认黑洞阻断。
不启用嗅探、TUN、系统代理或额外 DNS，不修改服务器配置。

`config.json` 含节点凭据，仅保存在此受限目录，SYSTEM/Administrators 可访问。
运行不写访问/错误日志，避免长期增长和凭据泄露；`Test` 的两份本地日志每次覆盖。
`release.json` 记录官方来源和可执行文件校验值。Xray 开机启动；进程异常退出由计划任务
最多间隔 5 分钟重启 3 次，不构成监控 HTTP 重试。

```powershell
$x = 'C:\ProgramData\TX-Monitor-Xray\xray.ps1'
pwsh -NoProfile -File $x -Mode Status
pwsh -NoProfile -File $x -Mode Test
pwsh -NoProfile -File $x -Mode Start
pwsh -NoProfile -File $x -Mode Stop

# 删除专用代理任务、二进制、配置及节点凭据
pwsh -NoProfile -File $x -Mode Uninstall
```

只卸载代理时，监控仍会按周期采样，上传将失败；需一起停止监控或配置可用的新出口。
代理卸载不清除监控 WRITE_TOKEN。两个运行目录与任务均独立于 MMD 源码目录。

节点配置查询只查看脱敏信息，**不要打印完整 config.json**：

```powershell
$c = Get-Content C:\ProgramData\TX-Monitor\config.json -Raw | ConvertFrom-Json
$c | Select-Object adapter, project_dir, http_proxy
Get-ScheduledTask -TaskName TX-Monitor,TX-Monitor-Xray | Select-Object TaskName,State
```
