# TX-Monitor 部署记录

日期：2026-12-03。正式目录 `C:\ProgramData\TX-Monitor`，计划任务 `TX-Monitor`。
操作说明：[独立监控 README](../tools/tx_monitor/README.md)。

## 当前结论

**2026-12-03 通用任务发现修订**：客户端已从固定R33/R34路径改为运行目录契约发现，
原公开Worker已由用户在控制台发布新增遥测白名单及过期处理。
R38当前attempt已通过新客户端只读实采；部署前后训练进程、计划任务和21项冻结源码核验一致。
端到端结果见文末“通用任务发现部署验收”。

下文02:xx UTC记录为初版R34上线历史，其“8字段/仅本地详情”等描述适用于初版，
当前接口以 [README](../tools/tx_monitor/README.md) 及 `worker.mjs` 为准。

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

## 通用任务发现部署验收（2026-12-03 13:55 UTC）

### 根因与修复范围

完整链路核对发现：

1. 原 `New-TxSource` / `Get-TxTask` 分别枚举固定launcher与R33/R34 pointer，
   `Get-TxProgress` 固定实验名和100/93端点，阶段逻辑缺少epoch1/epoch2/export。
2. `collector.ps1 -PublicOnly` 截断为8字段；即使本地识别，身份/loss/AMP也无法上传。
3. 用户提供的原Worker `/summary` 另有7个数值字段白名单；只检查received_at，
   stale时仍带回旧GPU、进度和ETA。原R38 epoch记录已有全部累计计数。
4. 旧ETA强制等3轮，且loss只用单字段覆盖，无法区分当前运行均值和最近完整轮均值。

修订 `mmd.ps1` 使用一层运行根、current pointer、request、真实launcher/子进程和
计划任务action匹配，阶段由stdout/stderr与退出记录判定。训练bounds来自已有provenance/
restore；后续缺少bounds的生产者可用request.monitor最小可选声明。
R38未新增监控元数据、未修改请求或训练代码。只有旧无attempt的串行控制器保留
显式兼容处理；正常任务发现及进度不依赖固定R编号。

`collector.ps1`扩展安全字段，缺失值null，明确host GPU scope；`monitor.ps1`沿用原调度/
DPAPI/HTTP/锁/限频。新增 `worker.mjs` 是用户提供原Worker的增量修订，保持原KV及
READ/WRITE认证边界。写入和读取均过滤字段；15分钟过期清空当前身份与遥测。

### 部署入口确认

- SSH只读检查 `C:\ProgramData`：发现 `TX-Monitor`客户端和`TX-Monitor-Xray`出口，
  未发现Worker/Wrangler项目或部署入口。两者不等同于Cloudflare服务端。
- 用户随后提供原Worker代码，并确认在现有Cloudflare控制台发布仓库
  `tools/tx_monitor/worker.mjs`；实际公开URL响应确认新契约生效。未读取任何令牌内容。
- Windows先在监控目录的 `staging-contract` 内隔离运行测试，通过后取得
  `instance.lock`，备份到 `backup-before-contract`，原子替换3个客户端脚本。
- 首次手动触发13:50:35返回`rate_limited`，正确保留限频；**13:55:19原SYSTEM计划周期
  自动上传HTTP200**，正文1388字节。不调整调度、时间槽或令牌。
- 使用FileSystemWatcher一次等待正常周期事件，无新增高频轮询。

### 实际公开接口与数据口径

公开地址：<https://tx-monitor.luchenrui007.workers.dev/summary>。
同次样本47个静态字段逐项一致；3个动态字段（ETA分钟数、日志年龄、完整记录年龄）
按GET时间推进。未认证GET `/status` 为401。原始验收文件保留本地忽略目录
`runs/ops/tx-monitor-verification/`；Windows受限监控目录保存
`acceptance-contract-deploy.json`、`acceptance-contract-cycle.json`。

| 项 | 13:55:19 UTC采集样本 |
|---|---|
| 任务 / 实验 | MMD-R38-C3-X / r38-c3 |
| attempt | attempt-20261203T130404552Z-332c15d5 |
| 状态 / 阶段 | training / fit |
| 最近完整 / 当前epoch | 4 / 5（总100） |
| 日志iteration / 进度 | 501/700（公开一基）/ 4.716% |
| 当前loss | 42.1418，current_epoch_running_mean |
| 最近完整epoch loss | 40.950357528414045，completed_epoch_mean |
| optimizer / AMP skip / EMA | 346 / 6 / 346，截至完整epoch4的累计值 |
| 边界尝试 / 跳步比例 | 352 / 0.017045（约1.7045%） |
| 整机GPU0 | 97%，6659/8151 MiB，60.19°C，47.46W |
| 任务GPU归属 | unknown；不把整机用量归为任务独占 |
| ETA | 901.7分钟，最近3轮平均567.788秒，仅训练 |
| 预计训练完成UTC | 2026-12-04T04:57:00.7288444Z（北京时间12:57；动态估计） |
| sampled_at | 2026-12-03T13:55:19.5803067Z |
| received_at | 2026-12-03T13:55:23.680Z（延迟4.100秒） |
| 采样时日志年龄 | 72秒；新鲜；完整轮次记录年龄489秒 |
| 评价结果 | null，当前尚未export/score |

最近完整轮次的loss/optimizer/AMP/EMA已与Windows实际 `train/epoch-004.json`
逐值核验。跳步比例是6/352，既不是microbatch比例也不是当前epoch实时跳步。
ETA采用完成轮次的测量耗时，不包含checkpoint写入、恢复、export及score时间，
不承诺固定完成时刻。首轮/两轮估计已由真实资产回放与测试验证，不必等第三轮。

### 阶段与训练连续性证据

- 13:30:58只读实查：epoch1进程13:08:27→13:18:08，epoch2进程13:18:09→13:27:54，
  两者exit0、CleanupOk=true；fit于13:27:56启动。未为验收触发切换。
- `test_tx_monitor_replay.ps1`从该真实attempt复制有界日志尾部、请求、provenance及
  epoch1/2 JSON至临时目录，按已发生阶段回放：epoch1为第1轮iteration700末日志、epoch2识别当前2/
  完整1且ETA样本1、fit识别当前训练且完整2/ETA样本2。fixture的mtime是回放时间，
  不是声称曾经在epoch1/2在线部署。
- 13:30实查fit epoch3；部署后13:50到epoch5 iteration201；13:55到501，训练持续推进。
- 部署前后均是同一launcher PID22432、创建时间13:04:04.722249 UTC；
  `MMD-R38-C3-X`持续Running、没有最终退出文件。训练任务XML哈希未变，21项
  provenance绑定源码哈希全部一致，配方与effective_config哈希未变。

### 必要测试

- Windows `test_tx_monitor_windows.ps1`：R34/R33既有状态约定、GPU解析、字段过滤、
  有界尾读、隔离网络失败、持久限频、重复锁、日志轮换，全部通过。
- Windows `test_tx_monitor_contract.ps1`：任意future launcher/run名、任务action身份、
  epoch1→epoch2→fit、单轮ETA、loss拆分、累计AMP/无效计数、过期日志、旧epoch隔离、
  export→score→completed/failed、旧终态、未知阶段、无归属Python、pointer/退出冲突、
  计划任务证据缺失、多个未完成阶段、R33尾段/旧EMA/串行控制器、最小可选契约、
  新request覆盖remembered旧任务，全部通过。
- Windows真实资产阶段回放通过；尚未实际发生的export/score/final状态仅称夹具验证。
- `node --test tests/test_tx_monitor_worker.mjs`：4项通过，覆盖认证/方法/大小上限/KV TTL、
  白名单、旧KV过滤、延迟/过期样本、过期日志、固定时刻ETA与null。
- `git diff --check`通过；未导入torch、加载检测器、启动CUDA或读取大型权重。

本次仅交付监控修订；工作区预先存在的R38训练部署修改及R40/R41研究文件原样保留。

### 下一正常周期与最终核验

**14:00:19 UTC第二个正常周期仍为HTTP200 / uploaded（1388字节）**。公开接口已自然
前进到第6轮iteration201/700、完整epoch5、进度5.287%；当前运行均值loss39.7178，
完整epoch5 loss41.46263339928218；累计optimizer433、AMP skips7、EMA433、边界440，
跳步比例0.015909。新增1次跳步来自完整第5轮记录，没有用第6轮iteration推断。
本轮训练ETA902.6分钟，最近3轮均值571.761秒，预计UTC12月4日05:02:52
（北京时间13:02:52）。公开GET时剩余分钟数按经过时间递减。

14:00:01再次核验：同一launcher仍在，任务Running，任务XML及21项源码身份未变。
最终部署脚本SHA与本地逐项一致（`acceptance-contract-hashes.json`）：

| 文件 | SHA256 |
|---|---|
| `mmd.ps1` | `bf2835924b9e97f2dbd13bb3642f20f0fc5d165a64b8237b4bc19434f65429be` |
| `collector.ps1` | `b2a5111be38764e42ca3e4011d3eefc894f7c77241296ce355fea95dd41b2473` |
| `monitor.ps1` | `7b4e436d9895838eeb64f18c9846d01895833c1dbaa233c205073ead639a1199` |
| `worker.mjs`（控制台发布源文件） | `0d2a011b484e8e6276a2712d05e24dea9b9ecd4dd73c7c51a915f87bc85a4a9a` |

README、部署记录及Worker源文件副本同步到ProgramData客户端目录用于运维归档；
这份Worker副本不在Windows执行，实际服务端仍是Cloudflare。未声称取得服务端部署
制品SHA；以用户发布确认及实际公开响应验收。
