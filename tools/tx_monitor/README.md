# TX-Monitor：天选独立监控

PowerShell 7 + Windows 计划任务，无第三方依赖。正式运行目录为
`C:\ProgramData\TX-Monitor`；运行时完全不依赖源码仓库或 SSH 会话。
本目录仅保存可复制部署的源码，三个 `.ps1` 文件可整体移至独立仓库。

## 组成与配置

- `monitor.ps1`：HTTPS、计划任务、Windows DPAPI、频率限制和有界日志。
- `collector.ps1`：通用 `nvidia-smi` 采样、有限文件读取、上传字段白名单。
- `mmd.ps1`：可选 MMD R33/R34/串行执行器只读解析；不导入训练代码。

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
任务状态为 `unknown`，GPU 采样和上传继续。原因仅记录本地。
未来支持其他项目时，修改配置及对应日志解析分支即可；没有插件装载机制。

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

每次 HTTPS POST `/status` **只发送**以下可公开字段：

`status`, `gpu_util`, `gpu_temp`, `vram_used_mb`, `vram_total_mb`,
`progress_percent`, `eta_minutes`, `exit_code`。

缺失值直接省略；显存是 nvidia-smi 的 MiB，进度为 0–100，ETA 为分钟。
`received_at` 完全由 Worker 生成。每次 UTF-8 JSON 强制不超过 8192 字节。
详细实验标识、Epoch、Iteration、Loss、功耗、评分只保存在本地 `sample.json`；
没有向现有公开接口暴露私有字段的可能，也无需改变云端架构。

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

1. 以实际 `-File ... -Mode Run` 执行器进程和后代 Python 为活动证据；
   忽略 SSH 命令包装器、`Get-Content -Wait` 和 `-Mode Wait`。
2. 匹配当前 attempt 的 `request.json` 与阶段记录；训练、导出、评分分别映射到
   `training`、`inference`、`evaluating`。启动/切换阶段为 `running`。
3. 只在当前任务的持久退出码存在且无活动子任务冲突时报告 `completed` / `failed`；
   证据缺失、冲突或无归属 Python 为 `unknown`。无任务为 `idle`；超过 24 小时的
   已结束记录不再作为当前完成/失败状态。
4. 无活动进程时仅检查明确的 current pointer、串行任务记录和上次观察的阶段。
   不递归扫描历史目录，不解析任意旧日志中的 traceback。
5. R34 总共 100 Epoch；R33 是 94–100 的 7 Epoch 尾段，进度按尾段计算。
   DEIM 日志的零基索引转换为一基 Epoch/Iteration。每次最多读取 32 KiB stdout 尾部
   及 3 个小型 epoch JSON；日志超过 15 分钟不再提供实时 iteration 或 ETA。
6. ETA 用最近三个完整 Epoch 的平均耗时估算，仅指训练结束，不包含后续导出/评分。
   日志里的 `eta` 是当前 Epoch ETA，不能直接当总 ETA。时间不足则省略。
7. 评分只从所选评估 attempt 或完成串行任务指定的 report 中取数值字段。
   R34 训练阶段没有实时验证分数，不回填历史实验评分。
8. 已核查 `live.json`：R33 中是一次性评估产物，R18 中是上游准入快照，均不当通用心跳。
   `stderr` 中的历史错误也不替代执行器退出码。

未适配的 MMD 执行器只报告 `running`；具体框架字段无可靠依据时省略。

## 安全验收

```powershell
pwsh -NoProfile -NonInteractive -File C:\Users\96451\projects\mmd\tests\test_tx_monitor_windows.ps1
Invoke-RestMethod https://tx-monitor.luchenrui007.workers.dev/summary
```

测试使用临时目录、合成凭据和关闭的本机端口验证失败/限频/锁/日志轮换，
不读取正式凭据、不写 Cloudflare、不操作训练任务。
上线记录见 `docs/TX_MONITOR_DEPLOYMENT.md`。

## 专用网络出口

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
