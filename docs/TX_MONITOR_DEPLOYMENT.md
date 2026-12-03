# TX-Monitor 部署记录

日期：2026-12-03。正式目录 `C:\ProgramData\TX-Monitor`，计划任务 `TX-Monitor`。
操作说明：[独立监控 README](../tools/tx_monitor/README.md)。

## 当前结论

客户端已安装并由 SYSTEM 独立执行。GPU、当前 R34 状态、5 分钟定时采样、
项目缺失时的 GPU-only 行为、DPAPI 跨管理员/SYSTEM 读取、限频、锁和日志轮换已验证。

**网络阻塞已解决，正式 WRITE_TOKEN 已由用户隐藏录入，SYSTEM 真实 POST 返回 HTTP 200。**
公开 `/summary` 已返回与本地样本一致的 GPU / R34 训练数据；未认证私有读取仍为 401。
后续正常 5 分钟计划周期再次返回 200，端到端验收完成。

## 实采证据

初始本地验收：2026-12-03 02:25:15 UTC 的计划任务样本（节选）：

```json
{
  "status": "training",
  "gpu_util": 72.0,
  "gpu_temp": 61.75,
  "vram_used_mb": 7117.0,
  "vram_total_mb": 8151.0,
  "progress_percent": 62.901,
  "eta_minutes": 511.3,
  "experiment": "r34-x-full",
  "stage": "fit",
  "epoch": 63,
  "iteration": 901,
  "iterations_per_epoch": 1000,
  "completed_epochs": 62,
  "total_epochs": 100,
  "loss": 29.0255,
  "loss_basis": "current_epoch_running_mean",
  "eta_basis": "last_3_epoch_mean_training_only"
}
```

该样本待上传的 JSON 仅 145 字节，包含契约中的公开字段；不含实验标识、Loss 或路径。
未发现当前任务退出码、当前 R34 评分，故省略。ETA 是训练阶段估计值，后续会变化。

另一次 SYSTEM 身份的同次 `nvidia-smi` 输出与解析结果逐值一致：

| 字段 | nvidia-smi | 解析值 |
|---|---:|---:|
| GPU 利用率 % | 30 | 30 |
| GPU 温度 °C | 57.47 | 57.47 |
| 已用显存 MiB | 7117 | 7117 |
| 总显存 MiB | 8151 | 8151 |
| 功耗 W（仅本地） | 50.33 | 50.33 |

不同采样时刻的 GPU 利用率/温度/功耗会变化，不将分时变化误作解析差异。

## 已执行检查

- 真实运行身份 SYSTEM / ServiceAccount；目录 ACL 仅 SYSTEM、Administrators。
- 两个触发器：开机、无限期 `PT5M` 重复；`IgnoreNew`；单周期上限 `PT2M`。
- 02:20 与 02:25 UTC 的独立任务采样均成功，不依赖提交它的 SSH 会话。
- 观察时监控进程数量为 0（短任务已退出，计划任务 Ready），无重复常驻实例。
- 合成凭据经管理员机器级 DPAPI 加密，由独立 SYSTEM 计划任务成功解密；
  测试凭据及临时 `TX-Monitor-Verify` 任务已删除。未读取任何正式令牌。
- SYSTEM 无项目配置/项目路径不存在时，都实采到了 GPU；状态为 unknown。
- `tests/test_tx_monitor_windows.ps1` 实际通过：
  - 当前执行器、子进程、日志查看器、历史失败隔离；
  - training / inference / evaluating / running / completed / failed / unknown / idle；
  - 进度与零基索引转换、测量型 ETA、无 GPU 数值时省略字段；
  - 上传白名单、32 KiB 有限尾读；
  - 临时环境内的网络失败退出、持久限频、防重复锁、128 KiB 日志轮换；
  - 配置缺失与项目缺失时保留 GPU。
- 部署后的三个运行脚本与源码副本 SHA256 一致。
- 当前串行训练请求内冻结的 13 个源码哈希全部匹配，R34 任务仍为 Running。
- 本地 `git diff --check` 通过。

## 接口检查

| 检查 | 实际结果 |
|---|---|
| Mac `GET /summary` | 200；已返回正式实时训练数据 |
| Mac 未认证 `GET /status` | 401 |
| Windows 直连（初始故障） | 20 秒超时 |
| Windows 经专用 Xray 代理未认证 `/status` | 401 |
| Windows SYSTEM 经相同代理 | 401，独立计划任务实测 |
| 非允许域名/子域/IP/端口 | 全部阻断，SYSTEM 实测 |
| 真实带 WRITE_TOKEN 的 POST | SYSTEM 原监控程序返回 200 / uploaded |
| `/summary` 显示新真实状态 | 与上传时本地样本逐项一致，无私有字段 |

没有访问带 READ_TOKEN 的私有数据，也没有改变 Worker 的认证行为。

## 凭据操作

用户已完成录入。未来轮换时在天选管理员 PowerShell 7 中执行（不要粘贴到聊天）：

```powershell
pwsh -NoProfile -File C:\ProgramData\TX-Monitor\monitor.ps1 -Mode SetToken
```

监控自动采样上传；也可触发一次（仍受持久限频约束）：

```powershell
pwsh -NoProfile -File C:\ProgramData\TX-Monitor\monitor.ps1 -Mode Start
pwsh -NoProfile -File C:\ProgramData\TX-Monitor\monitor.ps1 -Mode Status
```

期望 `last_cycle.result = uploaded`、`http_status = 2xx`，随后查询公开接口：

```powershell
Invoke-RestMethod https://tx-monitor.luchenrui007.workers.dev/summary
```

## 专用网络出口与正式验收

### 实际架构

```text
TX-Monitor (SYSTEM, 5分钟)
  → 显式 HTTP 代理 127.0.0.1:18797
  → Xray Core (SYSTEM, VLESS + REALITY)
  → 已有 wap VPS TCP 443
  → https://tx-monitor.luchenrui007.workers.dev
```

正式代理目录 `C:\ProgramData\TX-Monitor-Xray`，任务 `TX-Monitor-Xray`，开机触发。
节点来自 Mac 现有可用 Clash 配置；匹配 wap 节点并只读核验服务端参数。
未修改 VPS Xray/Hysteria2 配置或服务。

Xray HTTP inbound 只监听 IPv4 loopback 18797；路由使用 `AsIs`，精确匹配
`full:tx-monitor.luchenrui007.workers.dev` + TCP 443。默认及最后规则均为 blackhole；
没有直连回退、嗅探、TUN、系统代理、额外 DNS 或其他节点。

监控的 `config.json` 保留 `project_dir`、`adapter`，只新增：

```json
"http_proxy": "http://127.0.0.1:18797"
```

`monitor.ps1` 只增加 HttpClientHandler 显式 Proxy 配置；20 秒超时、5 分钟调度、
锁、持久限频、日志、DPAPI、公开字段白名单均保留。更新时使用现有排他锁，
没有重装监控、删除配置或读取/清除正式凭据。

### 官方二进制及兼容性

最初官方 `v26.11.9` 下载校验通过，但与现有 `25.3.6` 服务端 REALITY 握手失败。
诊断：TCP 可达；UUID、flow、SNI、short-id、公钥全部匹配；日志显示收到回落证书。
保持节点参数、路由不变，仅替换为与服务端匹配的官方 `v25.3.6` 即返回 401。
据此固定同版本客户端；没有新增第二条代理路径或升级服务器。

- 来源：`https://github.com/XTLS/Xray-core/releases/download/v25.3.6/Xray-windows-64.zip`
- 官方 `.dgst` SHA256 和 SHA512 均匹配，HTTPS 下载；SCP 后再次校验可执行文件。
- ZIP SHA256：`f407478fdc4a6b1760599b4d043ee99cadd396cb019b32ffb702ce154014b262`
- EXE SHA256：`a6a37bbc73a1eaa08abf0537e1d22097afa14be0d92c3ce8b8a808c16c205366`
- `release.json` 保存来源和校验记录；未安装 geodata 或额外组件。

### 按顺序执行的验收证据

1. `xray run -test` 成功；SYSTEM 任务 Running；仅一个进程/监听。
2. 天选经 loopback 代理未认证 GET `/status`：401。
3. SYSTEM 独立任务在 **02:46:29 UTC** 经代理访问：401。
4. SYSTEM 在 **02:46:53 UTC** 验证 `example.com`、Worker 子域、`1.1.1.1`、
   Worker HTTP 80 全部阻断；同时校验精确白名单及默认黑洞路由。
5. 完成前四步后通知用户；用户亲自使用原 `SetToken` 隐藏输入。
6. 原监控 SYSTEM POST 在 **02:50:19 UTC** 启动，返回 **200 / uploaded**，正文 145 字节。
7. 公开 `/summary` 与该次本地样本逐项一致：

```json
{
  "status": "training",
  "received_at": "2026-12-03T02:50:26.596Z",
  "gpu_util": 55,
  "gpu_temp": 57.78,
  "vram_used_mb": 7117,
  "vram_total_mb": 8151,
  "progress_percent": 64.701,
  "eta_minutes": 487.6
}
```

8. 本地 `sampled_at=02:50:19.8920172Z`；服务端 `received_at` 晚 **6.704 秒**。
   Epoch 65 / Iteration 701 来自当前 attempt 的真实日志；稍后日志自然前进到 801。
   同次 nvidia-smi 原始输出 `99, 59.75, 7117, 8151, 48.89` 与解析值逐项一致；
   此 GPU 采样晚于上传样本，动态利用率/温度/功耗变化正常。未认证 `/status` 再验为 401。

9. **下一正常周期自动上传成功**：计划任务 LastRun 为 **02:55:16 UTC**，
   `cycle.at=02:55:16.8756231Z`、`http_status=200`、`result=uploaded`，正文仍为 145 字节。
   此轮没有手动 Start/Run；验收仅等待文件变化事件。公开状态随后为：

```json
{
  "status": "training",
  "received_at": "2026-12-03T02:55:20.360Z",
  "gpu_util": 99,
  "gpu_temp": 58.59,
  "vram_used_mb": 7117,
  "vram_total_mb": 8151,
  "progress_percent": 65.001,
  "eta_minutes": 484.2
}
```

   本地 `sampled_at=02:55:16.8570769Z`，接收延迟 **3.503 秒**；各公开字段全部一致。
10. **02:56:20 UTC 最终训练检查**：R34 仍 Running，当前日志 Epoch 66 / Iteration 101，
    无退出记录；13 个冻结源码哈希全部匹配。Xray 任务 Running，仅一个 loopback 监听。

Xray 进程实测工作集约 17.3 MiB，唯一监听为 `127.0.0.1:18797`。
更新后的监控重新运行已有隔离测试全部通过，`git diff --check` 通过。

### 文件与运维

源码新增 `tools/tx_monitor/xray.ps1`、`verify-network.ps1`；最小修改
`monitor.ps1`；更新 README、本报告及 `.gitignore` 的本地节点/二进制忽略规则。
`collector.ps1`、`mmd.ps1` 以及训练代码没有本轮变更。

代理正式目录保存：`xray.exe`、`LICENSE`、`release.json`、官方 `.dgst`、`config.json`（节点凭据）、
`xray.ps1`、`verify-network.ps1`、两份覆盖式配置测试日志、脱敏网络验收 JSON。
目录及节点文件 ACL 仅 SYSTEM / Administrators。运行访问/错误日志关闭；临时诊断日志已删除。
临时 `TX-Monitor-Network-Check` 验收任务已卸载。

监控目录保留正式 DPAPI 凭据、配置和状态，附加少量固定文件名的本地验收 JSON。
两项计划任务的 Action/WorkingDirectory 都位于 ProgramData，删除 MMD 项目后仍可
独立运行，届时任务状态 unknown、GPU 正常上报。

管理员 PowerShell 7 命令：

```powershell
$x = 'C:\ProgramData\TX-Monitor-Xray\xray.ps1'
pwsh -NoProfile -File $x -Mode Status
pwsh -NoProfile -File $x -Mode Test
pwsh -NoProfile -File $x -Mode Start
pwsh -NoProfile -File $x -Mode Stop
pwsh -NoProfile -File $x -Mode Uninstall

# 查询监控代理地址，不打印含节点凭据的 Xray config.json
Get-Content C:\ProgramData\TX-Monitor\config.json -Raw |
    ConvertFrom-Json | Select-Object adapter,project_dir,http_proxy

# 独立检查，无凭据、不写 Worker
pwsh -NoProfile -File C:\ProgramData\TX-Monitor-Xray\verify-network.ps1 -Phase Worker
```

Stop 会禁用代理任务；Start 会重新启用。Uninstall 删除代理任务和整个代理目录，
不删除监控的 WRITE_TOKEN。卸载代理后需停止监控或更新监控出口配置。
常驻 Xray 异常退出最多间隔 5 分钟重启 3 次；监控 HTTP 请求仍无自动重试。

## 未进行的验证

- 经 READ_TOKEN 认证的私有读取（按约束未读取/传输 READ_TOKEN；未认证拒绝已实测）。
- Windows 重启前后开机触发、用户注销后的运行实测。
- 主动断开训练机网络再恢复的端到端试验；使用独立临时测试验证失败路径。
- 等待 R34 训练自然结束及后续导出/评分的实际阶段切换；契约场景测试已通过。

未停止、暂停或重启训练；未改配置、权重、融合配方或实验产物；未运行 GPU 训练/推理，
未修改训练计划任务、Job Object 或 GPU 互斥锁。
