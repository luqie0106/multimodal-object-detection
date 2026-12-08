# Test1000.zip 定向依赖审查

2026-11-29。范围：现行 V09 及其 F3/V06/V08 上游、已存在的相关提交/恢复入口、指定 Test1000 数据与 Mac 备份。仅只读审查和方案设计；未修改生产脚本、未删除 Test ZIP、未运行推理。

后续状态：本审查完成后，用户另行批准实施。已完成最小解耦、完整 SHA 与 CPU 验收，并删除 Windows 原 ZIP；见 [实施与执行报告](MMD_Test1000_zip_decoupling.md)。下文保留原审查时点结论和证据边界。

## 1. 结论

**原 ZIP 不参与现行模型的图像解码，也不作为数据文件装进提交包；它作为官方 Test1000 图像 ID 列表的来源，被提交前检查、历史上游验证、结果打包和最终交付验证反复打开。**

从数据语义看，可以用经过独立绑定的可信 ID/数据身份记录替代其常驻作用；但**当前实现不能直接删 ZIP 后继续原命令**，也不能只删掉 `r14_v09_submission.py:59` 的一个参数。现有 V09 对调用链源码做完整身份绑定，修改共享函数还会导致已封存交付的 `code_sha256` 不一致。

建议本轮继续保留。未来如果确有回收需要，采用下述有限、明确版本化的身份读取变更，并保留旧交付包与 Mac 原始 ZIP，验证通过后再单独授权清理。预计释放 **5,791,150,080 字节（5.3934 GiB）**；不计入本轮 B01–B04、C01 的清理收益。

### Windows 解压数据确认

13:43:25 UTC 定向检查 `C:/Users/96451/projects/mmd/datasets/Test1000/`，仅枚举这三个目录及原 ZIP 的目录信息：

| 模态目录 | 图像数 / 唯一 ID 数 | 与原 ZIP 的文件名和原始大小比较 |
|---|---:|---|
| `visible`（RGB） | 1,000 / 1,000 | 全部一致，零缺失、零额外、零空文件 |
| `infrared`（IR） | 1,000 / 1,000 | 全部一致，零缺失、零额外、零空文件 |
| `depth` | 1,000 / 1,000 | 全部一致，零缺失、零额外、零空文件 |

三模态 stem 集完全一致，**文件集合和大小层面完整**。本轮没有逐图解码或重新读取全部 payload，因此不把这一结果表述为新完成的三模态内容哈希验证。

Windows 现有 F3/V08/V09 的 `test_ids.json` 均与原 ZIP 的官方 visible 列表完全相同，且各自 manifest 中的哈希一致：

- `test_ids.json` 文件 SHA256：`7ae2c6944a108b38af09ad860969ab5d2f3855eb5af8a21388c1dd38c029b3d3`。
- 规范路径列表 SHA256：`d8a59206b60f139cf321de0aceab9474d2d3aa4a4dd2fe360567e0b6ea8c21df`。
- V09 RF identity 现存 1,000 个 RGB 输入哈希；其文件 SHA256 为 `2fa5258fa8186f2ddd1eac67323e1750a2349fbfdae5b8f04133cbc50c752c86`。

## 2. 实际调用链与 ZIP 用途

```text
run_mmd_r14_v09_windows.ps1
  ├─ preflight / pack / verify / audit / project / final
  │   └─ r14_v09_submission.arguments(): test_zip=datasets/Test1000.zip
  │       └─ sources()
  │           ├─ r13_v08_submission.production()
  │           │   └─ r10_joint_submission.verify(historical_package_sha256=...)
  │           │       └─ baseline()
  │           └─ r13_v08_submission.sources()
  │               └─ r10_joint_submission.baseline()
  │                   └─ r8_f3.verify_test1000(..., test_zip, ...)
  │                       └─ ZipFile(test_zip).namelist(): 读取 visible/ 下图像名称
  └─ collect
      └─ r14_v09_rf_native.collect()
          ├─ inputs('test', datasets/Test1000)：枚举解压图片，检查配对模态
          ├─ 已封存 V08/test_ids.json：校验官方 ID
          └─ prepare_layout() / RF DataModule：从解压图片读尺寸、哈希和像素
```

关键位置：

- [r14_v09_submission.py:56–72](../r14_v09_submission.py#L56)：ZIP 与解压目录是两个独立参数。
- [sources:115–121](../r14_v09_submission.py#L115)、[verify:183–190](../r14_v09_submission.py#L183)：即使 `load=False`，仍走上游核验并读取 ZIP ID。
- [r10_joint_submission.py:33–51](../r10_joint_submission.py#L33)：F3 验证之后才加载解压目录和候选。
- [r8_f3.py:167–173、213–220、237–247](../r8_f3.py#L167)：三个入口均只读取 ZIP 文件名列表，未读 ZIP 内图像 payload；与解压 visible 路径和保存的 `test_ids.json`/哈希对照。
- [r4b_collect_candidates.py:145–170](../r4b_collect_candidates.py#L145)：图像来自解压 `visible/`，检查同相对路径的 `infrared/`、`depth/`。`image_list_sha256` 哈希的是路径列表，**不是图像内容**。
- [r14_v09_rf_native.py:23–39、49–52](../r14_v09_rf_native.py#L23)：RF 原生推理使用解压图片，记录逐 RGB 图像 SHA256；直接 `collect` 的这一部分不要求打开原 ZIP，但标准启动流程在前后检查阶段仍要求 ZIP。
- [r14_v09_submission.py:170–225](../r14_v09_submission.py#L170)：`results.zip` 写预测 TXT；`project_version.zip` 写源码、身份与说明，数据和模型是外部依赖。两种产物不包含 Test1000 原始 ZIP。
- [r14_v09_delivery_audit.py:14–16](../r14_v09_delivery_audit.py#L14)：交付修复/核验会先调用 `v09.verify`，因此也存在传递 ZIP 依赖。

**分类：** ZIP 是官方 ID/来源一致性检查输入，同时构成生产执行的前置依赖；不是现行推理的像素数据源，不是最终提交必须附带的数据包。现有 ZIP ID 检查本身也不证明 IR/Depth payload 的逐字节完整性。

## 3. 其他已存在的实际依赖

| 链路 | 具体依赖 |
|---|---|
| R4B 提交核验/项目包 | `r4b_submission.read_ids()`（38–41）、`verify_results()`、`pack()`，从 ZIP 取官方 visible ID。 |
| R7 F2 | `r7_f2_runtime.pack_test1000()`（224–227）、`verify_test1000()`（306 起）；`run_mmd_r7_f2_windows.ps1` 要求 `-TestZip` 并解析存在路径。 |
| R8 F3 | 上述三处 ZIP ID 读取；`run_mmd_r8_f3_windows.ps1` 和 `run_mmd_r8_night_windows.ps1` 传递/检查 `-TestZip`。 |
| R8 RT / R9B | `r8_rt_submission.baseline()`（76–93）调用 F2 验证后再次读 ZIP ID；`r9b_submission` 复用此 baseline；对应 PS 启动器检查参数和文件存在。 |
| R10 联合提交 | `r10_joint_submission.baseline()` → F3；联合 CPU 启动器与 full-training 的后续提交入口传入 ZIP。训练本身不因该 ZIP 读取图像。 |
| R12 V07 / R13 V08 | 都沿 `r10_joint_submission` 复核 V06/F3；PS plan 保存 `test_zip`，V08 Resume 还要求路径等于原 plan。 |
| 交付/恢复 | V09 delivery audit 以及上述原入口的 verify/project/resume 都可能重新读取 ZIP；Mac 的 `local_delivery_acceptance.json` 属于包/文本/哈希验收证据，不能代替原入口的运行依赖。 |

定向检查的数据准备代码以现有目录、图片、标签或 COCO manifest 为输入；未发现本链路在每次训练/推理时从 Test ZIP 自动解压。首次部署、重新提取损坏/缺失数据仍需要可信源归档，可从保留的 Mac ZIP 恢复。没有据此推断所有第三方通用下载/解压工具都无需 ZIP。

## 4. 可信身份与最小修改方案（未实施）

### 4.1 可以复用什么

- 已封存的 F3、V08、V09 `test_ids.json`，分别由 `submission_manifest.test_ids_sha256` 绑定；V08 manifest/project 又由 `mmd_r14_v09.json` 的固定 SHA 绑定。
- V09 `rf-test-native/identity.json` 的逐 RGB 输入 SHA；既有 `V09/delivery_audit.json` 记录 1,000 张输入与 RF 产物已完整哈希通过，Mac `local_delivery_acceptance.json` 记录 1,062 个交付文件验收、包内外 manifest 一致。
- 三模态 ZIP central-directory 路径、大小和 CRC 可保存为轻量归档来源记录。CRC 与目录一致不是新做的 payload SHA 证明。

不能只在 ZIP 缺失时从当前目录动态生成一份“官方 ID”，然后与自己比较；那会失去独立的来源身份约束。RGB 图像 SHA 也不能冒充三模态完整 SHA 清单。

### 4.2 最小可行变更边界

1. **形成单份不可变 Test1000 身份记录**：沿用已有可信 `test_ids.json` 原始字节及其固定哈希，关联已接受的上游 manifest/package SHA；记录三模态相对路径、大小、配对关系、原归档位置/身份。可复用已有 RGB 内容哈希；对 IR/Depth 若缺乏可信逐文件内容记录，后续单独授权一次离线验证再封存，不在本次扩大 I/O。
2. **只替换官方 ID 读取接口**：增加显式 `--test-identity`（与 `--test-zip` 二选一），统一验证独立固定哈希后返回与原 ZIP 完全相同的排序 ID。现行 V09 最窄共享改动点是 `r8_f3.py` 的三处 ID 读取，以及 V09 参数/启动入口的显式身份传递；保留 ZIP 模式，不改模型、候选、融合、坐标或提交格式。
3. **处理代码身份，而不是放宽核验**：旧 V09 `provenance()` 使用当前 `code_identity()`，`r8_f3.py` 也在其源码绑定集合内。旧交付目录/manifest/package 保持原字节，不能把新源码 SHA 回填进去。为新入口建立独立版本/新 job；核验历史 V08/V09 时通过已固定哈希的原始 project package 验证历史源码，再验证数据/候选/结果一致性。`r10_joint_submission.historical_sources()` 已有这种区分历史源码身份的局部模式，可复用思想，无需通用新框架。
4. **保持旧恢复契约**：未迁移的 R4B/F2/R8RT/R9B/V07/V08 原入口仍需原 ZIP，可从 Mac 恢复原路径后运行。只有实际需要常用的入口进入这次迁移范围；不能宣称改两处就使所有历史命令免 ZIP。修改 V08 Resume plan 或已封存代码身份不属于最小方案。

因此，**解除“常驻 Windows”在技术上可行，但完全透明兼容所有原生产/恢复命令并非零成本**。当前仅有约 5.39 GiB 的收益，优先完成已授权约 15.012 GiB 清理更划算；本次保留 Test ZIP 的具体原因是仍生效的入口与历史源码身份契约，而非模型必须从 ZIP 推理。

### 4.3 必要验证（未来授权后执行）

- 同一官方 ZIP 模式与身份记录模式返回的完整 1,000 ID、顺序、`image_list_sha256` 完全相同；三模态同名配对齐全。
- 缺图、额外图、重复/大小写冲突、篡改身份记录、错误固定哈希必须失败；具备可信内容哈希的文件发生同大小替换也必须失败。
- 使用既有候选做 CPU-only 核验：旧 `results.zip`、所有 TXT 字节、测试 ID 和冻结配方不变，历史 package/manifest 哈希不变；新执行 provenance 单独记录，不覆盖旧交付。
- 原 ZIP 缺席的新模式能通过必要 preflight/verify；原 ZIP 模式保持可用；未迁移旧入口明确要求恢复 ZIP。无需额外 GPU 推理。
- 未来删除前再核实 Mac 完整备份与恢复路径；无须为完成本次只读方案重新哈希整个 Test ZIP。

## 5. Mac 原始 ZIP 与完整性证据

位置：`/Users/hualaiwu/Downloads/Test1000.zip`，**5,791,146,877 字节**，3,003 个 ZIP 目录条目。

本次定向复核 Mac 目录签名与先前 Windows 记录一致：

`73a129e97628e285a37c62b6f728b17003f11f67937cc52fa156fa323369932e`

签名覆盖所有成员的名称、原始大小、压缩大小、CRC 和压缩方式；已有同大小/同目录元数据的两端证据。没有找到本次可引用的两端 Test ZIP 完整 SHA256 对比记录；Train2000 的完整 SHA 不能套用到 Test1000。未来如授权删除 Test ZIP，完整备份验收仍应补齐。

既有 V09 delivery 中的 `zip_crc_passed` 指交付/提交 ZIP 的验收，不能误标为原始 Test1000.zip payload 已完整校验。

原始证据：`runs/ops/storage-cleanup-20261129/windows_test1000_review.json`、`mac_test1000_backup_review.json`；其中 Windows 查询仅读取指定 3,000 个文件的元数据、ZIP 目录及上述 manifest/identity，无递归全盘扫描。授权清理结果见 [MMD_storage_cleanup_execution_20261129.md](MMD_storage_cleanup_execution_20261129.md)。
