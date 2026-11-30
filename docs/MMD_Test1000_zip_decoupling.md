# Test1000 ZIP 最小依赖解耦与验收

2026-11-29。依据本轮明确授权与 [定向依赖审查](MMD_Test1000_zip_dependency_review.md) 实施；不修改模型、推理、评分、融合或冻结配方。

**已完成：最小解耦、两端完整 SHA、三模态内容身份封存、CPU 回归及无 ZIP 生产验收均通过。Windows 原 ZIP 于 14:25:14 UTC（北京时间 22:25）删除，实际释放 5.3934 GiB，可用空间增至 75.9828 GiB。** [机器可读执行记录](MMD_Test1000_zip_decoupling_execution.json) 保存完整哈希、修改文件、回归和删除证据。

## 实现范围

| 文件 | 修改 |
|---|---|
| `r14_test_identity.py` | 新增固定 SHA 绑定的单份 Test1000 身份读取、三模态覆盖/大小与内容校验、封存 F3/V09 源码身份核验。 |
| `r8_f3.py` | F3 验证入口可显式接受可信身份记录；旧候选使用已验证的封存 F3 源码哈希。ZIP 模式保留。 |
| `r10_joint_submission.py` | 沿 V09→V08→V06→F3 调用链传递显式身份参数，加载旧候选时传入封存运行身份；打包闭包包含新 helper。 |
| `r14_v09_submission.py` | 增加 `--test-identity`、`--source-job`、只读 `--historical-package`；新 job 单独记录执行协议/数据身份，历史 manifest 不改写。 |
| `run_mmd_r14_v09_windows.ps1` | 新生产 plan 显式绑定 identity 路径/哈希；所有阶段传递 identity；拒绝用新执行协议 Resume 旧 job。 |
| `tests/test_r14_test_identity.py` | 针对 ID 等价、缺失/额外/重复图、身份篡改、同大小内容替换、历史包篡改及配方不变的 CPU 回归。 |

当前 R15 launch 绑定 29 个源码项，R18 approval 绑定 1,983 项。上述六个文件与两集合均无交集；`mmd_r14_v09.json` 属于 R15 绑定，保持原字节。未修改训练环境、checkpoint 策略或审批契约。

### 身份与历史源码处理

F3 旧候选的 `runtime_sha256` 包含 `r8_f3.py` 自身哈希。修改该文件后直接使用当前源码哈希会错误拒绝旧候选。因此新身份模式先核验固定哈希的 V08 `project_version.zip`、包内 `test_ids.json` 和 manifest，再从包内取得原 F3 源码哈希；其余运行依赖仍按原函数校验，没有忽略候选身份差异。

原始 F3 源码 SHA256：`ba4efe4e86ecf8ed2dda71f1f553cbe51b52dad07fb594b41c379dfb5ffae37c`。

旧 V09 的 `code_sha256` 由已固定的原始 V09 project package 全部核验；新执行代码不回填旧 manifest。新 job 使用 `execution_protocol=mmd-v09-sealed-test-identity-v1`，单独记录新源码和数据身份；`VERSION`、冻结 recipe、模型和预测格式不变。

原入口 ZIP 模式保留；所有旧恢复流程应恢复原 ZIP 和对应原源码，不以缺失 ZIP 触发自动兜底。Windows 原源码四个文件另保存在 `runs/ops/testzip-decouple-20261129/original-source/`，并与旧路径基准记录绑定。原始 V08/V09 project package、manifest、候选、结果不覆盖。

历史复现的精确恢复范围是：将 Mac 原 ZIP 恢复至 `datasets/Test1000.zip` 并核对下方 SHA，再从原 V09 project package 或 `original-source/` 恢复 `r8_f3.py`、`r10_joint_submission.py`、`r14_v09_submission.py`、`run_mmd_r14_v09_windows.ps1` 的旧字节，在保留的原环境和数据/候选路径执行旧 `verify`。这组原源码＋ZIP 已在本次部署前实际 CPU 验证通过；恢复时应先保存新执行版本，不修改封存包或旧 manifest。

## 数据身份与完整 SHA256

官方原归档：

- Mac：`/Users/hualaiwu/Downloads/Test1000.zip`。
- Windows：`C:/Users/96451/projects/mmd/datasets/Test1000.zip`。
- 两端各读取 **5,791,146,877 字节**，低优先级、串行完整 SHA256：

```text
e66a0097b8c91b5f3a55a42410a360ec9e59e5133b2ac9d4eb19cfdddc8dff4a
```

Mac 使用 `taskpolicy -b`、nice 19、4 MiB 分块/20 ms 间隔，150.01 秒；Windows 后台 CPU/I/O 模式、4 MiB 分块/25 ms 间隔，完整 ZIP 哈希 45.67 秒。

封存时还顺序读取原 ZIP 的 3,000 个成员及解压文件，逐项 SHA256 一致；visible/infrared/depth 各 1,000 个，ID 配对一致。RGB 的 1,000 个内容哈希另与既有 V09 RF identity 相同。原 ZIP 与解压数据的完整身份封存阶段共 274.91 秒，未推理或解码模型输入。

唯一数据身份记录：

`C:/Users/96451/projects/mmd/runs/data/mmd-test1000-identity/identity.json`

记录 SHA256（写入 helper 固定常量）：

```text
247dc78ba0ae15b9653ab25dec60cef3ef8b2efdd58acbc272852609dd971931
```

记录包含官方排序 ID、原归档 SHA/大小、三模态逐文件大小/SHA/原 ZIP CRC，以及可信 V08/V09 package/manifest 与原 F3 源码身份。完整记录置于忽略的运行数据目录，不把比赛数据清单纳入 Git；Mac 审计证据目录有同哈希副本。

## 新生产与历史核验入口

新 Windows launcher 默认绑定 `runs/data/mmd-test1000-identity/identity.json`。直接调用 Python 时显式指定同一路径；身份文件哈希不匹配即失败，不从当前目录生成替代官方 ID。

```text
python r14_v09_submission.py verify --job runs/val/mmd-r14-v09-jobs/job-20261128-224548 --test-identity runs/data/mmd-test1000-identity/identity.json --historical-package
```

上例仅只读验证固定原 V09，保留其历史源码契约。新 CPU 生产 job 可使用 `--source-job` 指向既有 RF 候选，避免重复推理；不得复用旧交付目录来写新协议。`preflight` 核对三模态内容 SHA，后续验证继续核验身份与已有上游、候选和提交契约。

打包的新项目会带上同哈希 `test1000_identity.json`；解压的图像、原环境、上游封存包及候选仍是原有外部依赖。执行时指定这份身份记录即可，不需要还原原始数据 ZIP；历史模式则按上一节恢复原环境/源码/ZIP。没有自动下载或自动提取逻辑。

## 证据位置

`runs/ops/testzip-decouple-20261129/`：Mac/Windows preflight、两端完整 SHA、seal、原源码备份、旧入口基准、部署、CPU 单测及无 ZIP 生产验收日志。初次 Windows seal 在读取归档前因 Windows API 句柄类型设置失败而退出，修正调用类型后执行成功，失败证据保留；没有改变训练进程优先级。

## 已完成的前置验收

- 原源码＋原 ZIP：Windows `verify + check_project` 通过，1,000 图、100,000 框，未初始化 CUDA。原 `results.zip` SHA256 为 `55a25292cefba7c75081b86aa74fe88458b8ace335a4d8ad296c69c076fd6563`。
- 原 V09 package SHA256：`4cd37ac51a1c34590ccaf73221a7bfbcc170975a9dd79eff601a5a8a92bee1f0`；原 manifest SHA256：`315dd48a48c450edc70fd06aa163f67ff08e4695998a8dd759790e7abcc4ae42`。
- Mac 对原 V08/F3 与 V09 封存包核验通过，V09 501 项历史源码身份均与包内记录相符；改动前四个原源码文件与封存包字节身份完全相同，恢复证明写入 `historical_restore_proof.json`。
- Windows 7 项身份定向测试、3 项既有 F3 回归均通过；PowerShell parser 检查通过。Mac 7 项身份测试通过。没有安装缺失依赖；Mac 首次 unittest 模块入口因仓库 `tests/__init__.py` 引入未安装 cv2 而失败，改用定向 discover 入口通过，原失败记录保留在会话中。

CPU 重新打包时 ZIP 容器时间戳可以变化，因此验收比较完整 1,000 个 TXT 的逐字节内容、ID、框数及全部格式规则；不把新 ZIP 的文件哈希必须等于旧 ZIP 作为判据。旧 `results.zip` 本身保持原始 SHA 不变，新 job 记录自身的新 ZIP SHA。

## 无 ZIP 的实际生产验收：通过

验收期间将原 ZIP 临时停放为同目录 `Test1000.testzip-validation-held.zip`，原始 `datasets/Test1000.zip` 路径确实不存在；新代码没有读取停放路径，验收脚本在 `finally` 中恢复原名。新生产 job 为 `runs/ops/testzip-decouple-20261129/production-check/`，复用既有 RF 候选，未执行 collect。

Windows 单进程、单线程 CPU 验收 765 秒，全部通过：

1. 原始 ZIP 不存在时，`preflight` 全三模态内容 SHA 与上游/候选核验通过。
2. 同条件下显式历史模式验证原 V09 manifest、package、候选和结果通过。
3. 新 `pack → verify` 通过，所有 **1,000 个预测 TXT 与原提交逐字节一致**；ID、100,000 框及提交规则不变。
4. 新 `audit` 独立 CPU 重放融合通过，`project → final` 通过；配方及数据身份一致，新源码身份完整记录。
5. 原 `results.zip`、project package、submission manifest、test IDs、independent audit 的 SHA 均保持不变。`torch.cuda.is_initialized()` 为 false。

新结果 ZIP SHA256：`fe2349b6e9acaa1c41420c47d33a2707a99f7801b7c553112ae95d997c15b703`；新 manifest SHA256：`d7d8163d0b9426035589a4216dfe05bac54d29341f4a12f651232ed5df8d0133`。

融合库在既有候选上产生的零面积框跳过提示保留于 stderr；这是未变的原融合逻辑，逐 TXT 对比和独立 audit 均通过，未为此修改预测处理。

## 最终定向删除与保护结果

删除对象仅为 `C:/Users/96451/projects/mmd/datasets/Test1000.zip`。删除前复核原 ZIP 的 device/inode、大小、修改时间及 nlink 与完整哈希时相同，通过独占句柄检查当前使用状态并在该句柄上删除；关闭后确认路径不存在。

| 项目 | 字节 | GiB |
|---|---:|---:|
| 删除前可用空间 | 75,794,808,832 | 70.5894 |
| 删除后可用空间 | 81,585,958,912 | **75.9828** |
| 删除文件分配量 / 实际可用增量 | **5,791,150,080** | **5.3934** |
| 加上前轮 B01–B04、C01 的累计实际释放 | **21,910,081,536** | **20.4054** |

删除前重新核验 R15/R18 绑定集合的 **2,000 个不同文件**全部哈希匹配；R15 launch 和 R18 approval 文件 SHA 不变。完成时 R15 仍为 `running/deimv2-large-1400-train`，R18 为 `waiting/upstream; A: wait`。

Mac 原 ZIP 的路径、大小、文件身份与修改时间在最终汇总时再次核对不变。Windows 完整解压数据、数据视图、标注、候选、原生产资产和历史证据保留。C02–C10、D01 继续暂缓，没有清理其他 A 类资产。

本轮除 6 个实现/测试文件及文档/执行记录外，未修改其他生产代码、冻结 recipe 或训练绑定文件；未启动 CUDA、重复推理/训练、安装依赖或进行全盘扫描。一次性操作脚本和原始输出保留在忽略目录，无常驻管理/缓存系统。Git 未提交或推送。
