# R38/R39 双线工程交付与执行边界

日期：2026-12-03。R35～R37研究及交叉审查正式结束。本次依据用户已定路线进行工程转化，**R38/C3-X与R39/C4-X均保留，未重新比较优先级**。正式最佳V16为59.1%、榜一63.4%，均为用户回报。新路线没有训练结果或预期收益承诺。

## 启动条件

### R38

R34完成100轮和H600预定评分不代表生产结束。必须由用户审查结果、确定生产接入、冻结正式候选，完成必要Test1000推理及提交文件，确认R34全部GPU任务结束，再明确授权R38。启动入口要求相应确认，不监视R34自动接续。本次不注册自动启动R38的任务、不提前做CUDA准入。

固定Train1400/RGB1024/100轮/Final100 EMA，优先b2/a8；从原公开COCO权重初始化。75%槽位保留R28配方，25%固定.625四角裁片监督，保留有效相交GT及空窗。资源不足时记录实测交用户决定，不静默改L、输入、batch或轮数。

### R39

独立`handoff/r39-c4`分支供队友直接获取；不覆盖`route2-teammate`或正在进行的1280多模态工作。必须先确认1280训练、推理、评分完整结束，并取得用户或队友明确授权。若1280结果支持更有价值的后续方向，C4可保持待执行。

固定精确官方DEIM-D-FINE-X、HGNetv2-B5、Objects365→COCO发布权重，Train1400/RGB1024/100轮/Final100 EMA。公开权重不作为排程阻塞项，不下载或加入外部训练标注。物理batch/累积按真实2080 Ti准入确定，正式开始前冻结，恢复不任意互换。

## 最终独立审查的工程口径

- R39物理b1关闭批内MixUp，保留Mosaic；b2/b4启用时检查不同源图混合，有效batch不决定批内增强。
- R39采用官方ModelEMA已有warmup机制，冻结decay=.9999、warmups=1000，按成功optimizer更新推进；不自建EMA框架、不按H600选EMA超参。
- R38/R39均区分累积边界、成功optimizer更新、AMP跳步、EMA更新。EMA只随成功更新；8800是Train1400按有效batch16每轮结算尾组的100轮预期边界数，不是必须成功的EMA更新数。
- R39保留原生逐微批criterion归一化，再按实际累积组归一化梯度。最后8图单独结算，1400图每轮88边界。它不完全等价于物理batch16，包含匹配、GT/DN归一化及HybridEncoder训练态BN差异，不重写criterion追求数学等价。
- R39使用明确100轮LR与增强阶段，warmup=0安全；首个实际更新LR和恢复计步有明确契约。R38保持成熟数据进度LR口径，不借修复EMA重写调度。
- 固定Final100后，R39完整H600验证采用事先固定的低频阶段与最终验证，不以诊断分数选轮、回滚或改变配方。

## 获准后最小真实GPU准入

CPU证据不替代以下真实设备检查；本次没有执行这些GPU项目。

**R38：** 按原b2/a8、RGB1024，覆盖两个真实空窗构成的batch、真实密集裁片batch与原增强阶段；检查原生matcher、FGL、完整backward的loss/梯度有限，记录实际DN Query数量、显存峰值和吞吐。保留所有有效GT及空窗。核对累积、AMP跳步/EMA、完整状态恢复，满足资源条件再进入100轮。

**R39：** 核查当前真实torch、torchvision、CUDA构建及驱动，不能把历史2.1.2+cu121当作当前环境；FP16 AMP，模型/optimizer保留FP32，Turing不依赖BF16/TF32加速。对稀疏、密集、尾组实测loss、AMP跳步、首步LR、累积边界、尾组归一化、EMA及恢复时钟。preview含非方形真实图，同机同EMA比较官方val loader和exporter输入张量、预处理、类序、尺寸与坐标合同；不要求跨GPU逐行相等。

官方源码及CPU检查确认的真实兼容问题由实施报告列明；服务器运行修复由能SSH的队友Claude做最小根因处理，必要时使用独立环境，保护1280主线。任务运行必须独立于SSH/Agent会话，训练结束立即推理、评分、记录，然后才进入下一项任务。

## 统一评价及资产交接

接口见[MMD_R38_R39_evaluation.md](MMD_R38_R39_evaluation.md)。默认V16，只有用户明确批准才更换生产基准；两条路线使用同一明确基准。R34 H600属于训练内诊断，不能用它做融合权重搜索、checkpoint择优或独立泛化收益声明。Train1400的H600仍有图像留出参考价值，但历史选择及共享场景偏差保留。

原生候选优先在模型所在机器导出，传标准化缓存及模型身份回主线评价，评分端不要求重传C4权重或在天选重推理。实际浮点差异与近并列原序保留；不强制重排Test1000。输出单模mAP50–95、AP75/AP90、尺寸覆盖、新增高IoU覆盖及实际融合留存、固定add4边际；有依据时可增加一个替换对照。两路线训练完成后才考虑联合融合，不开展无依据网格或Test1000调参。

已有评分环境真实八图回放回执位于[统一CPU证据](evidence/r38_r39/)，可直接复用；其他评分环境必要时只补同一有界回放。源代码、权重、数据和运行产物身份应随交付保留，checkpoint/候选/环境留在Git外。

统一评分已完成的本地证据：Mac现有`fusion`环境，6项接口回归通过；完整26项历史评分资产字节核验通过；固定8图真实V16重放800框逐值相等，未重算AP。仅复制既有候选和头，无新增GPU推理。最终审查修复了接收端必须核对原生模型/EMA/输入合同，以及服务器单模预检查必须使用传入的原标签/尺寸路径两处接口问题。

## 本次保护范围

最新起点`origin/main=343140fe401c0b5c5cce3856218c3f4424a56ace`，队友`route2-teammate=52ce139d5852688437e17dd70fd576b82cb4567f`、`research/r31-codex-route2=58ebe9d6699a5d0382549518a8d20dff0e1444d0`。C3/C4独立工作树实施，主线原有监控工具及`.gitignore`未提交改动保持用户所有权。`upstream`仍指向Hongyao-Chen/MMD_baseline；项目交付只推个人origin。


## 最终工程收尾与版本

本次复用既有实现与研究，完成最终修复回执、独立提交、主线集成和交付。R38实现提交`27a6165`及最终补充`43b1657`已集成main，后者主线等价提交为`2d4ed70a2074fbab43d5c3c0830255e01936124b`。R39实现提交`a8567ba`、最终修复`784a195`和回执文档修订已交付独立分支 **`handoff/r39-c4=4e8beb0121e163d1f5b32ef56c0f440773adf8cd`**。两者均继承main最终评分修复`7159c8c`。独立树中原先分别复制的评分提交产生add/add合并冲突，全部以main已验收的最终四个评分文件解冲突，未重新设计评分算法。

| 范围 | 复用证据与最后补齐 | 未完成的实际执行 |
|---|---|---|
| 统一评价 | 已有6项CPU接口回归、26项资产核验、8图800框逐值重放；本次不重跑 | 新候选Final100 H600导出与统一评分 |
| R38 | 保留原10项本地CPU回执；仅补跑已有MixUp和真实CPU GradScaler溢出/EMA/恢复两项，均通过；[最终回执](evidence/r38/final_fix_cpu.json) | 未找到R38真实Windows loader回执；Windows loader、真实GPU空窗/密集/阶段准入、恢复、100轮及导出评分仍待授权 |
| R39 | 保留实际模型转移/1024前向/128小模型生命周期、1400/88时钟/尾组/模拟跳步证据；找回真实Windows四批loader回执，核心5文件哈希匹配；仅补跑已有MixUp/官方EMA warmup测试通过 | Linux当前环境、真实FP16/显存/吞吐/两进程恢复、同EMA非方图val/export对齐、Final100及评分仍待授权 |

R39证据位于独立分支`docs/evidence/r39/`，其`delivery_sources.json`明确区分执行时哈希与最终交付哈希。旧模型回执早于EMA warmup覆盖，epoch旧回执没有执行时源哈希，不补造。最终已归档同一Windows attempt03的loader及`windows03_monitor.json`：exit0、实际子进程峰值RSS594.477MiB、最低可用RAM6079.996MiB、8.063秒、单线程/BelowNormal、CUDA未初始化；四批数据未随机命中Mosaic，密集增强覆盖留给GPU准入。前两次路径分隔符和输出目录失败分别披露，不拼接为成功；R39 CPU计划任务均已注销。`final_checks.json`另存最终窄范围检查与源码身份。

R38的Prepare入口最终为`prepare-loader`，仅真实loader、不建模、不加载checkpoint；原10项回执不冒充最终12项全套运行。最终helper计数更正为12并补runtime哈希。两路线均不把8800累积边界强制当成8800成功EMA更新。

本任务没有安装依赖、下载数据或新权重、启动GPU，未连接队友Linux服务器。Windows访问限于只读资源/已有缓存传输及上述低负载CPU loader验收；没有改变R34资产、环境、优先级或排程，没有注册R38自动接续任务。监控工具、`.gitignore`原有未提交改动保留且不提交。`route2-teammate`和`research/r31-codex-route2`不改写，upstream不改动。交付仅推个人origin。

队友入口见[MMD_R38_R39_claude_prompt.md](MMD_R38_R39_claude_prompt.md)。R39完整可执行命令在其独立分支的`docs/MMD_R39_claude_handoff.md`。接管收尾至此结案，不自动转入后续实验。最终推送SHA及远端一致性以本次交付消息和`git ls-remote origin`为准。

### 获取与执行入口

```bash
git fetch origin
# 当前Mac主线：保留未提交监控工作，检查后只做快进
git switch main
git pull --ff-only origin main

# 队友独立目录，不切换1280工作树
git worktree add -b teammate/r39-c4 ../mmd-r39-c4 origin/handoff/r39-c4
git -C ../mmd-r39-c4 rev-parse HEAD
# 应为4e8beb0121e163d1f5b32ef56c0f440773adf8cd
```

R38精确Prepare/Start/Resume/Status/Stop及结果拉回命令见[MMD_R38_implementation.md](MMD_R38_implementation.md)。Windows部署前仍需保留其工作区并检查差异；只在R34生产结束后更新执行目录并按明确授权启动。R39源码、预训练权重及数据路径、SHA256、CPU/GPU准入、训练恢复、原生导出、立即评分和脱离SSH运行命令全部在独立分支完整handoff中。
