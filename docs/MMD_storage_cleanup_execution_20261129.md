# MMD 定向存储清理执行记录

2026-11-29。用户明确授权仅清理 **B01、B02、B03、B04、C01**。原审计清单保持历史时点语义，实际执行以本文及 [机器可读执行记录](MMD_storage_cleanup_execution_20261129.json) 为准。

后续独立授权：Test1000.zip 已完成最小依赖解耦及全部验收，于 14:25 UTC 删除，另释放 **5.3934 GiB**；两轮累计 **20.4054 GiB**。见 [Test1000 实施报告](MMD_Test1000_zip_decoupling.md) 与 [独立执行记录](MMD_Test1000_zip_decoupling_execution.json)。本文以下保留首轮五项清理的原始记录。

## 1. 执行结果

**五项全部成功删除，退出码 0，无阻塞项。Windows 实际增加可用空间 16,118,931,456 字节，即 15.0119 GiB。**

| 空间观测 | UTC 时间 | 字节 | GiB |
|---|---|---:|---:|
| 操作开始、Windows 全量哈希前 | 13:40:12 | 59,306,450,944 | 55.2334 |
| 删除前、Windows 全量哈希后 | 13:42:38 | 59,305,852,928 | 55.2329 |
| 删除后 | 13:42:40 | 75,424,784,384 | **70.2448** |
| **删除阶段实际增加** | 约 2 秒 | **16,118,931,456** | **15.0119** |

删除阶段可用空间增量与五个文件实际分配字节总和完全一致。哈希期间系统/训练有 598,016 字节净写入，因此不把整个操作窗口的净变化与删除量混为一谈。

### 实际删除对象

| ID | Windows 完整绝对路径 | 删除时分配字节 | 状态 |
|---|---|---:|---|
| B01 | `C:/Users/96451/AppData/Local/pip/Cache/http-v2/e/4/c/1/c/e4c1c3d458d390a2af21e13d54a4efade7121849028f26cfa96b630b.body` | 3,273,064,448 | 已删除 |
| B02 | `C:/Users/96451/projects/mmd/runs/ops/r15-preparation/windows-download-interrupted.partial` | 36,372,480 | 已删除 |
| B03 | `C:/Users/96451/projects/mmd/runs/val/mmd-r14-astra-artifacts.zip` | 116,305,920 | 已删除 |
| B04 | `C:/Users/96451/projects/mmd/runs/val/mmd-r16-astra/evidence.zip` | 69,955,584 | 已删除 |
| C01 | `C:/Users/96451/projects/mmd/datasets/Train2000.zip` | 12,623,233,024 | 完整 SHA 匹配后删除 |

操作前逐项比对审计记录与当前路径、NTFS device/inode、大小、修改时间、属性、nlink，五项均一致且 nlink=1。删除时重新验证打开句柄的文件身份，使用独占访问确认未被其他读写句柄占用，并在同一句柄上标记删除；关闭后逐个确认路径不存在。没有目录递归删除或通配符清理。

## 2. Train2000 完整 SHA256 与训练依赖

两端均完整读取 **12,623,232,865 字节**，SHA256 完全一致：

```text
791d84337b8cc2e6428c36db895570cc846f9937cb451cd5ae2ca42527954116
```

| 端 | 路径 | 完成时间 UTC | 用时 | 优先级与节流 |
|---|---|---|---:|---|
| Mac | `/Users/hualaiwu/Downloads/Train2000.zip` | 13:39:23 | 329.70 秒 | `taskpolicy -b`、nice 19，4 MiB 分块，块间 20 ms |
| Windows | `C:/Users/96451/projects/mmd/datasets/Train2000.zip` | 13:42:38 | 145.27 秒 | Windows 后台 CPU/I/O 模式，4 MiB 分块，块间 40 ms |

两个大文件哈希串行执行。Mac 校验前后及 Windows 删除完成后的 Mac 路径复核，文件身份/大小/修改时间一致；**Mac 原始 ZIP 保留**。首次 Mac 启动因 `taskpolicy` 路径写为 `/usr/bin` 而在读文件前退出，随后改用系统实际路径 `/usr/sbin/taskpolicy` 成功执行，未重复完整读取。

Windows 当前 `runs/data/mmd-r11-coco/manifest.json` 指向已解压的 `C:/Users/96451/projects/mmd/datasets/Train2000`，counts 为 train 1,400、val 600；train/val 示例图片、labels 目录均存在。已核对实际 Windows 源码与本地审查源码 SHA 相同：

- `r15_deimv2.py:113–114` 使用该 manifest 的 `dataset/visible` 与 COCO annotations。
- `r18_cascade.py:192–206` 使用 `LoadImageFromFile`、相同提取目录及 annotation。
- C2 复用 DEIM 配置/读取链。

上述训练链路不从 Train2000 原 ZIP 读取图片。提取数据、视图、标注、split 和训练环境未进入删除集合。

## 3. B 类校验与保护确认

- B01 对应审计确认的独立 Torch 下载缓存 body；保留的根目录官方 `torch-2.7.1+cu128-cp310-cp310-win_amd64.whl` 及 torchvision wheel 在删除前后身份/大小/修改时间均相同。
- B02 的完整 RF 初始化权重保留并通过相同元数据检查；只删除指定 partial，原失败记录、日志和 admission 文件保留。
- B03 删除前新完整 SHA：`cd4d64929f699682877b373fd8655dd41074c972c7221f3c8717ca38a206f5eb`，与既有 Mac 验收相同。Mac 和 Windows 167 个提取 manifest 文件存在/大小检查通过。
- B04 删除前新完整 SHA：`d8b54fa89fd242d82622e35b54dae67a2823537ace8c28843fdb65a00258c994`，与审计时已完整校验的 Mac ZIP 相同。两端 84 个提取 manifest 文件存在/大小检查通过；Mac 原 ZIP 保留。
- 五个目标与 R18 的 **1,983 个授权绑定路径无交集**。R18 approval 文件 SHA 在操作前后相同；根 wheel、完整 RF 权重、研究 manifests、Train COCO manifest/train/val annotations、Test1000.zip 均通过删除前后元数据不变检查。
- 完成时 R15 状态仍为 `running / deimv2-large-1400-train`；R18 仍为 `waiting / upstream / A: wait`。未启动/停止/重配训练、推理或评分任务，未改参数、环境、checkpoint 策略、授权或调度契约。

**C02–C10、D01 暂缓；全部 A 类保护。** 附加 Test1000.zip 审查仅查询目录元数据与实际依赖，结论与最小修改方案见 [Test1000 ZIP 依赖审查](MMD_Test1000_zip_dependency_review.md)。该 ZIP 未删除，生产代码未修改。

## 4. 证据与交付范围

本地原始执行记录存于已忽略的 `runs/ops/storage-cleanup-20261129/`：

- `windows_preflight.json`：指定目标/保留文件身份、提取数据 manifest、初始 R15/R18 状态。
- `mac_train2000_sha256.json`：Mac 完整 SHA、字节数、耗时及身份。
- `authorized_input.json`：此次固定五项执行输入。
- `windows_execution.jsonl`：逐项校验、删除时间、真实路径、分配量、可用空间及最终状态。
- `windows_execution.stderr.log`、`exit_code.txt`：空 stderr、退出码 0。
- `windows_test1000_review.json`、`mac_test1000_backup_review.json`：附加只读审查证据。

所有输出/错误直接写入本地独立日志；没有传输资产、安装依赖、重新全盘扫描或引入常驻清理任务。执行用一次性本地脚本通过 SSH 输入运行，Windows 未落地新清理服务或计划任务。本轮未提交或推送 Git。
