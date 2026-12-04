# R43 C4 资产接收与独立融合研究

数值任务在天选 Windows `fusion` CPU 环境执行。资产从 AutoDL 直传天选；Mac 仅同步代码、读取小型报告。

## 执行入口

在 Windows 项目根目录用 PowerShell 7 调用：

```powershell
./research/r43/launch.ps1 -Stage inventory -Attempt inventory-02
./research/r43/launch.ps1 -Stage small -Attempt receive-score-01
./research/r43/launch.ps1 -Stage checkpoint -Attempt checkpoint-01
./research/r43/launch.ps1 -Stage analysis -Attempt analysis-01
./research/r43/launch.ps1 -Stage sources -Attempt sources-01
./research/r43/launch.ps1 -Stage receipt -Attempt receipt-02
```

这些是本次已使用的 attempt 名；启动器拒绝覆盖。复核或恢复选择新名字。`small` 自动依次接收→准入→统一评分；`checkpoint` 独立接收→CPU EMA 审计，不阻塞评分。已有完整文件只核对 SHA 并复用；`.part` 通过 OpenSSH `sftp get -a` 续传，最终核对字节数与完整 SHA 后原子发布。失败部分保留，哈希错误不会自动清空或冒充成功。

所有子进程 stdout/stderr 直接重定向到不同文件，各阶段退出码及总退出码持久化。计划任务脱离 SSH 运行，BelowNormal，CUDA 禁用。研究四进程、每数值库一线程；统一评分器沿用其既有两线程设定。

## 资产及研究

- 接收：`runs/incoming/r43-c4/`，仅 Final100 checkpoint，`endpoint/report.json` 为原始 sidecar。
- 日志及结果：`runs/research/mmd-r43/<attempt>/`。
- [protocol.json](protocol.json)：固定 C4×4，V16、历史 CB-V16、含 Full 的 V26 代理三上下文；复用原始头、基准和几何数据。
- [analyze.py](analyze.py)：新增 C4 几何、残差、输入池独有信息、真实 WBF 簇、阶段留存、尺寸/类/场景/原折切片；两项新组合评分，V16+C4 和历史基准评分复用。
- [source_audit.py](source_audit.py)：补齐实际执行源码小文件，核对 Train1400/H600 身份与100轮时钟。
- [receipt.py](receipt.py)：归档成功、失败及修复回执，核对 V26 原交付字节。

结果与完整证据索引见[交付报告](../../docs/MMD_R43_C4_receipt_and_fusion.md)。`receipt-02`增加保存数组的最终新增/原基准已覆盖区分；`receipt-01`原件保留。

既有单独 R43 定义在本次可见仓库中未定位；本协议明确记录依据为当前授权、R38/R39冻结接口及R42正式基准。没有据此声称覆盖不可见的额外要求。

### 已修复的验收问题

`inventory-01` 的服务器非交互 PATH 不含 `python3`，改用现有 `/root/miniconda3/bin/python`。`checkpoint-01` 已传输并通过完整SHA，但过严的所有张量有限值断言拒绝原生 `decoder.anchors`；官方源码用 `torch.where(valid_mask, anchors, torch.inf)`，修订审计核对+inf恰为无效mask补集。`checkpoint-audit-02` 复用本地已验SHA文件，不重新下载。
