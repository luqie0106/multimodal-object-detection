# R32 正式生产｜V14 LocalCredit-Final 与 V15 固定融合

Windows `MMD-R32-Production-v14-v15-01` 退出 **0**，完成两个版本。**建议优先 V14；V15 是无学习头备选。** 当前线上最佳仍为用户回报的 V12 57.7%。Test1000 没有公开 GT，没有提交平台或消耗次数。

## 选择与冻结

只依据 H600 选型。[配对评价](MMD_R32_astra_research.md)的最高方案 59.432479% 需要队友 R6/R7 权重，目前无法按原身份在本机推理。就可执行方案而言，V14 H600 五折 OOF **58.862027%**，较 V12 +0.311289 pp（场景条件 95% 区间 [−0.253548,+0.728711]）；V15 固定配方 **58.820731%**，较 V12 +0.269994 pp [−0.381281,+0.564161]。V14−V15 的 +0.041296 pp 区间也跨零。V14 的差异在最终选框及排序；V15 保留 WBF 分数。两者合用同一 GPU 导出，未另行生产得分相近的 Best93。

冻结摘要 `6dca8521dc338bfb2a53326dbe2f2e26ba899ff72f6f9b8a74a38e735f792d94`；[输入快照](evidence/r32_astra/production/input.json)、[选择记录](evidence/r32_astra/production/v14-v15-selection.json)和[赛规证据](evidence/r32_astra/production_admission.md)。H600 来自官方 Train2000；离线学习式后处理有“可结合其他机器学习算法”的条款支持。课程 PDF 未给出对各公开权重的逐项批复；项目依据是既有公开预训练权重许可的用户确认。没有引入外部训练图像。

- **共享亲本**：冻结 V12 的 16 个原始流和增强 W 的完整前截断成员；复用 4,000 个已完成的局部视图。新增唯一 GPU 亲本为 R28 DEIMv2-X RGB1024 Final100 FP32 EMA。checkpoint SHA `592ccd9ca0c2e9bb4d7418f5854584cef18e0416050490514aad0b9271c136ff`，EMA 指纹 `10e3574912bb267dd53327aa7e9599a564b78d7ac31f3ee33b08f41d17f8425c`。官方 RGB/ImageNet 变换、query×class 原生 top300、截断前置信阈值 0、裁剪，无原始 NMS。测试输入无标签。原 V12 的 RGBDT 成员保留 IR 和深度通道；新增 X 只读 RGB。
- **两版融合**：X 先类内 NMS .70，作为最后一个成员以权重 4 加入；含 V12 亲本共 19.5，WBF .75、avg/no-overflow，与原 cutoff 一致。V15 直接取 top100。V14 取有效前 200，以原 `a1024` RGBDT 和 XFinal NMS .70 作证，按固定 32 个特征、固定评分变换和 top100 导出。全量头 `ca8d8f4ee15be0fd9b620b697860dd9564103c93deae078a4875f4fac66e37a6` 包含在 V14 配对代码包内。**V14 的 H600 数字是折外结果，并非此全量头的独立成绩。**
- **执行**：CPU X 适配准入通过，无 H600 检测器前向；生产共一份 XFinal 1000 图推理，两个版本共享。Windows 在打包前重放历史 V12 和两个冻结输出的逐 TXT 字节，核验代码包内容、images、框和分数。主任务与 ready、XFinal-1、finish 退出码均为 0。未用测试集进行研究或决策。

## Windows 产物签收清单

Mac 交付根目录：`/Users/hualaiwu/Documents/mmd/runs/ops/r32-production/v14-v15-01/delivery/`。同一版本目录的两个文件须配对。

| 相对路径 | 字节数 | Windows SHA-256 |
|---|---:|---|
| `V14/results.zip` | 2,486,657 | `a42faf6a3c2240269628847dd8b00ca1bcba73aa6f265ee6203bbecc30c53c94` |
| `V14/project_version.zip` | 6,391,420 | `f867ffc5ab6b4a9c3037c7600b47981a96bc72432a388a07e706f8150b278f50` |
| `V15/results.zip` | 2,503,756 | `0fa55482ad2276d77a5e69b2acd8dc6cad08582e67592eb9308080e0fdf2bc5c` |
| `V15/project_version.zip` | 6,391,106 | `23073bd68795d94b431ce2283729d70239c2c1974f66f1ab249023e07e62c455` |

**Mac 已签收四包，字节数、SHA-256 与上表完全相符。** [V14 验证](evidence/r32_astra/production/V14/mac_validation.json)、[V15 验证](evidence/r32_astra/production/V15/mac_validation.json)：每版 1000 个与官方清单匹配的 TXT、100000 框；六列实字段、类号 0–11、每图 ≤100 及有限正宽高检查通过；结果包 CRC 和每版代码包 562 个成员的内部清单通过。所有输出保持 Windows 冻结字节。

两处签收异常均未触发重新推理。首次直接传代码 ZIP 因中继链路慢而超时，改用本机已封存 V12 代码包作字典，通过 SSH 传输二进制差分并无损重建。首次 Mac 验证器另对**反算四角**加了非赛规的 `1e−7` 阈值：V14/V15 分别有 26/25 行触发，最大偏差约 `1.25e−7`。原生 WBF 在 FP32 内累加坐标，结果文件将中心、宽高各自舍入 8 位。赛题规定的六个实字段全部合法；保留首次诊断，并按两个单位尺度 FP32 ULP 加十进制舍入误差核查四角。没有裁剪或人工修改一个预测，没有以验证结果换方案。

[X 推理](evidence/r32_astra/production/XFinal-1/process.json)用时约 338 秒，[CPU 融合、回放和封包](evidence/r32_astra/production/finish/process.json)约 557 秒；两个进程树清理后活动数均为 0。[Windows 完成时间](evidence/r32_astra/production/final.json)为 05:57:51 UTC，主任务退出 0。

原始生产目录、权重、完整候选与提交包均在 Git 之外；只提交小型验证和来源证据。R28 训练、排序研究和正式生产均已停止；需解除的唯一亲本依赖见[两个权重的大小、SHA 和原路径](evidence/r32_astra/production_admission.md#2-两个必须找回的文件)。
