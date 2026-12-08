# V24～V27正式生产与交付

2026-12-04。用户已认可[R38×Round8联合分析结案](MMD_R38_Round8_production_decision.md)，授权四版全部正式生产、三份共享Test1000原生候选及提交包/项目版本包交付。后续明确修正执行设备：**1280权重从AutoDL拉到天选，全部新增推理在天选执行**，服务器仅用于固定资产核验与传输。

**交付完成：八份正式ZIP全部位于Mac [`submission/V24-V27/`](../submission/V24-V27/)，完整SHA和ZIP/文件数/预测格式核验通过。最终项目文件数97/100/100/99。** 未自动提交比赛，未启动C4，冻结配方保持不变。

## 冻结身份与授权

原配置 `mmd_r38_round8_production.json` 保持字节不变，SHA：

`f97c1937166a7f2deca61a4cc5fac49ca5140af184a48a7106c471c02d2ef5e7`

配置中的`test_execution_authorized=false`是冻结时状态；本次用户授权由独立计划任务的`request.json`记录，不回写旧配置或改变哈希。

| 版本 | 追加至完整V20 | 总权重 |
|---|---|---:|
| V24 | C3 Final100×4 | 28.5 |
| V25 | C3×4 + 1280 Final100×4 | 32.5 |
| V26 | C3×4 + 1280 Best79×4 | 32.5 |
| V27 | 1280 Best×2 + Final×2 | 28.5 |

固定按V24→V25→V26→V27执行，每版完成融合后立即完成格式/身份/ZIP/逐文件SHA校验与配对项目包，再开始下一版。原V20亲本、4000个W视图、全量RealCredit头、R6/R7证人以及NMS/WBF/cutoff/top100均沿用原合同。

## 权重传输

来源：`root@region-41.seetacloud.com:23509`，目录 `/root/autodl-tmp/deimv2_work/runs/deimv2l_rgbir_fuse_1280/`。只读核验：

| 文件 | 字节 | SHA256 |
|---|---:|---|
| best.pth | 132119132 | `0f271d57ebcec623ee73eb173cfd2bece4e149db4068676477512fe12d58d5f7` |
| epoch100.pth | 526873422 | `e888d72ed1cb1cf7751d115a7648e0059b95c6fca63f933c7f52c10a8b0d45ed` |
| effective_config.yml | 6617 | `c5d86d5b1180c5e402c3174f955860bd9a10f32a27aaf9b8fee40810cb6023fa` |

三份模型/导出胶水源码SHA及`engine/backbone/dinov3/layers/block.py`服务器兼容补丁与既有签收完全一致。数据经Mac私有忽略目录中转后送至Windows同名`runs/ops/r38-round8-production/incoming/`，原权重不改写。[来源及Mac签收记录](evidence/r38_round8_production/source_transfer.json)。SSH口令仅用于本次认证，未写入项目文件或执行记录。

## 新增工程入口

- `r38_round8_test_export.py`：一个亲本/进程，固定FP32原生top300；逐图输入内容SHA、模型/EMA精确加载、原生行序、缓存绑定；完整缓存直接复用，中断时只继续未完成图。
- `r38_round8_production_contracts.py`：独立的冻结及Test候选身份验证，绑定候选/索引字节与官方1000ID。
- `r38_round8_produce.py`：一次加载历史候选和W视图，4个CPU图像工作线程×2数值线程；按版串行完成融合、验证、打包、发布。调用原冻结`r38_round8_fusion.predict`。
- `run_mmd_r38_round8_production.ps1`：独立计划任务、GPU互斥、Normal优先级、stdout/stderr直接分离落盘、最终退出码及Job Object清理记录。无自动训练或比赛提交。

原训练及研究入口保持原样。本次未运行新的H600 GPU回放、评分、研究、参数搜索或checkpoint选择；1280沿用已验证R7 Windows原生路径、完全相同模型胶水和固定1280配置，保留实际FP32数值输出。

## 执行事件

1. 初次AutoDL自动登录未分配交互认证终端而失败；改用控制终端后正常认证。来源端未启动推理，固定权重/配置/源码SHA与冻结记录一致。
2. C3 `c3-01`：计划任务退出0，1000图各一次前向，299961行原生候选，300.922秒；checkpoint载入张量逐值验证，EMA指纹与H600原导出一致。候选SHA `91743cceb102d8a08b92952029db54284c382821d27d96aa255e8584cd5d3114`。
3. 天选网络中断期间，Best文件已传完整、Final文件为0字节。用户恢复设备连接后，终止本会话挂起的传输进程，完整校验Best后复用，仅重传未完成Final及小型配置。保留已完成C3缓存，没有重复推理或覆盖完整历史生产资产。
4. 两份1280权重均已在天选重算完整SHA并与冻结身份一致；Final后续传输退出0。Best/Final合计658992554字节。服务器端未运行推理，SSH连接完成资产提取后关闭。

## 三份原生候选：全部完成并共享

| 亲本 | 原生行数 | 新前向／复用图数 | 用时秒 | 候选完整SHA256 |
|---|---:|---:|---:|---|
| C3 Final100 | 299961 | 1000／0 | 300.922 | `91743cceb102d8a08b92952029db54284c382821d27d96aa255e8584cd5d3114` |
| 1280 Best79 | 296335 | 1000／0 | 490.766 | `e55f73d8e88de56d17172691aae50fae9f354a49dc9d92fbc7f3ffc3074e5d6a` |
| 1280 Final100 | 299893 | 1000／0 | 492.016 | `26056a9f5489156f4109072ebb34e0a96be21828fd4f89fdc527113996e286ff` |

三份候选各生成一次，每份1000个唯一官方ID，四版共享；C3/Best/Final各独立计划任务均退出0。读取前核对checkpoint完整SHA，严格加载`ema.module`并逐张量验证FP32字节；C3加载指纹与既有H600导出一致，1280绑定原模型胶水、1280配置和服务器兼容补丁。保存的逐图索引绑定RGB（1280另含IR）官方内容SHA、原生行序与行数。候选gzip和索引完整SHA复核通过。

天选GPU环境为torch2.7.1+cu128、torchvision0.22.1+cu128、NumPy2.2.6、Pillow12.3.0、transformers4.51.3。FP32、batch1、原生query×class top300、无源NMS；RGB→IR六通道、RGB模型内ImageNet归一化和原始clip语义保持。推理峰值reserved：C3 554MiB，1280两份各656MiB。没有运行H600评分或更换任何亲本。

## Mac离线期间的Windows生产

用户合盖离线前，任务 `MMD-R38-R8-Production-Chain` 已由Windows Task Scheduler持有。它等待已授权Final导出exit0及SHA固定的`production-ready.json`，随后串行执行候选准入→逐版融合/验证/精简打包→证据记录，完全不依赖Mac或SSH会话。该链最终退出0。

生产顺序及完成时间（UTC）：

| 版本 | 开始 | 已验证打包完成 | 预测TXT／框数 |
|---|---|---|---:|
| V24 | 07:05:44 | 07:10:27 | 1000／100000 |
| V25 | 07:10:27 | 07:15:29 | 1000／99985 |
| V26 | 07:15:29 | 07:20:29 | 1000／100000 |
| V27 | 07:20:29 | 07:25:32 | 1000／100000 |

V25少15框符合既定cutoff及每图**最多**100框合同，没有补框或调整阈值。全链生产及独立包复现1294.484秒，Normal优先级、4个图像工作线程及每数值库2线程，峰值工作集约2.10GB。原V20固定8图迁移检查逐TXT相等；每版打包后在独立解压目录、移除仓库PYTHONPATH，执行精简包的`replay.py`，1000图逐TXT与该版正式结果完全一致，然后才开始下一版。这是必要交付验证，不是参数选择；没有检测器重复前向。

## 精简包与运行依赖

项目包包含：离线候选融合入口`replay.py`、逐函数保留原数值表达式的`runtime.py`及来源SHA、该版冻结配置、外部候选/W视图/部署头SHA清单、模型来源及权重SHA、原生导出入口、对应新亲本配置、RGBIR胶水（使用时）、一个DEIMv2运行时源码树、必要依赖声明和简要README。官方注册表导入的模型/数据/优化器模块按依赖保留；未使用的solver训练入口移除。

没有模型权重、部署头张量、原生候选、数据集、推理中间产物、训练日志、研究报告、实验台账、虚拟环境或嵌套压缩包。外部历史候选与4000视图按SHA供应即可精确离线复现；历史检测器不会被精简包重新训练/推理。原始完整研究、模型和生产资产都保留天选。

打包收尾的独立CPU依赖检查发现原生配置文件后缀`.json`不被官方YAMLConfig接受。保留首次失败目录`package-final-01`和原105文件包，改为`.yml`且保持配置字节不变，修正仅包内原生入口路径；未重新导出或融合。同时补齐上游`LICENSE.md`并按版移除不需要的新亲本配置/胶水，最终包写入独立目录`delivery-final`。正式`results.zip`及已通过1000图验证的`runtime.py/replay.py/replay.json`保持逐字节一致。

## 最终正式交付

Windows最终包：`C:/Users/96451/projects/mmd/runs/ops/r38-round8-production/delivery-final/`。Mac：`/Users/hualaiwu/Documents/mmd/submission/V24-V27/`。

| 版本 | results.zip字节 | project_version.zip字节 | 项目递归文件数 | Mac核验 |
|---|---:|---:|---:|---|
| V24 | 2499658 | 177871 | 97 | 通过 |
| V25 | 2501116 | 185794 | 100 | 通过 |
| V26 | 2506347 | 185825 | 100 | 通过 |
| V27 | 2503623 | 183496 | 99 | 通过 |

所有版本满足项目文件数<1000，也低于建议800；无嵌套压缩包。每版目录内分别为正式`results.zip`和与之对应的`project_version.zip`，不要跨版配对。[完整SHA清单](evidence/r38_round8_production/SHA256SUMS.txt)及[Mac签收回执](evidence/r38_round8_production/mac_receipt.json)。

| 版本 | results.zip SHA256 | project_version.zip SHA256 |
|---|---|---|
| V24 | `bfed29743a63297cdce6382286644882881b6459c25ddf8391d568642595ab7a` | `8c6c7f95efe1ce92b2bb7f14b38ae34ce2c17f425bb24e72ce247698587e4d89` |
| V25 | `b7cf8ef507a5b01cf5abcb395f42d3459bbbd5aa5d91e19c24f93ff6b9ae1d15` | `22bcf7ed4e19c66efc3b2efa2d3dec798c699bb09c2904dd2afa28c9ce1e7855` |
| V26 | `e00128f61723947800c9dd1de35ed682b7a637f6976410014a3552bba9f36adb` | `50473e8505b4e83729655856110a8b84f46ccfe826550863ad09fe25a2bda2f1` |
| V27 | `059d5f83cc67f1830ccbeaa29f8b66596b88d80e60f50428ef55b51db1e909d5` | `230a792350d253a751e227b988bbdd3998f67e1012fa4b94752f8566e92d241f` |

`package-final-02`纯打包收尾退出0，首次后缀失败原件和原包保留。收到用户降低验收要求后，停止额外独立环境验证、依赖递归及重复回放；最终仅检查ZIP CRC、文件总数、源/配置绑定、完整SHA和提交结果格式完整性。Mac签收时间UTC `2026-12-04T07:40:20.524609+00:00`，四版全部通过。

最终预测各1000个官方TXT、类别0～11、有限归一化坐标/分数、每图≤100框；V25实际99985框，其余各100000框。包内冻结配置SHA保持原值；最终结果SHA与首次正式生产完全一致。网络切换造成的拉取超时只补传文件，没有重跑推理/融合。天选原始候选、权重、完整日志、研究资产及V20原产物均保留。

**本批正式生产交付结案。** 下一步仅由用户手工选择对应版本的两个ZIP提交平台；不根据Test1000或线上反馈修改本批配方。
