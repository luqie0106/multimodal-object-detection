# R31/R32 双亲本正式生产交接

**更新：** 下文的严格同序阻塞是历史状态。经用户修改跨设备准入要求，已完成双亲本各八张复核并启动正式生产；见[最新生产记录](MMD_R32_neartie_production.md)。

**资产取得进展（取代下文准备阶段的缺件描述）：** Windows 已实际签收两个 checkpoint、R6 原版源码包及 R7 服务器改动的 `engine/backbone/dinov3/layers/block.py`。[实机长度和 SHA](evidence/r32_cross/windows_asset_receipt.json)。R6 包完整 SHA 为 `d44c292aa6994743f4ae0e5e4ed90e91cf073b0c820354b713063feb466e5c81`；早期 S 模型台账的后缀有误，源机归档中 `src`/`configs` 下 112 个 Python/YAML 文件与实际运行树逐文件一致。定向核对的队友候选目录中是原 H600 导出；未取得合格 Test1000 亲本。`native-01` 在固定 H600 首图的原始行回放失败，未开始 Test 推理。

**正式生产被两个亲本的原生顺序检查阻止，尚无新 Test1000 推理或 V16/V17 提交包。** 源端原环境为 RTX 2080 Ti（无 TF32）、torch 2.1.2+cu121。天选 RTX 5050 关闭 cuDNN 和 matmul TF32 后，R6 首图通过，第二图失败。R7 单独启动，首图失败。原 `rtol=0`、`atol=1e-4` 和逐行同序要求均未更改。

| 来源 | 独立失败原件 | 对该图的 H600 专用诊断（0 基排名） |
|---|---|---|
| R6 | [native-05，退出 1](evidence/r32_cross/native-05/final.json) | [`hehe_278_000002_066_00000050.png`](evidence/r32_cross/diagnosis/R6.json)：原始 300 行全部能与归档唯一对应，226、227 名互换。归档中两框置信度仅差 `1.4901161193847656e-08`。 |
| R7 | [native-r7-02，退出 1](evidence/r32_cross/native-r7-02/final.json) | [`002687.png`](evidence/r32_cross/diagnosis/R7.json)：原始 300 行也都能唯一对应，208、209 名互换；均为类 5。按原排名比较会把不同位置的两个框相减，最大坐标差 0.841327。 |

诊断只解释两张失败图，不能证明全部八张合格，更不是准入凭证。它没有改动任何候选顺序。两份 `parity/*.json`、两份 `cache/*/report.json`、`v16-v17/delivery` 在两个任务退出后均不存在。源端本次 `nvidia-smi -L` 没有列出设备，原 venv 的 CUDA 初始化报告没有 NVIDIA 驱动。保持原门槛的解阻途径是可复现原顺序且获准用于正式推理的环境，或已有两份符合冻结契约的正式候选；如改变跨设备近并列的**准入判定**，需用户明确授权后重新核验全部固定样本。

本次主选 V16、V17，V18 为无学习头回退。三者依赖同一对亲本。当前 V14 线上 58.4%、V15 58.3%、V12 57.7%；对手 56.6%、领先 1.8 pp；阶段目标 58.6%。

## 配方与已验收范围

| 版本 | 冻结方案 | H600 历史代理 | Δ V12 |
|---|---|---:|---:|
| V16 | Cross 后追加 XFinal ×4，迁移原 R31 RealCredit | 59.432479%（场景折外） | +0.881741 pp |
| V17 | R31 Cross + RealCredit | 59.316770%（场景折外） | +0.766032 pp |
| V18，仅合规回退 | Codex Cross，无学习头 | 58.915378%（固定） | +0.364641 pp |

[冻结清单与原始评分摘要 SHA](../r32_cross_recipe.json) · [Windows 字节核验](evidence/r32_cross/windows_inventory.json) · [CPU 回放原件](evidence/r32_cross/fusion_replay.json)。窗口和融合均按 [R31/R32 数值接口](evidence/r32_cross/fusion.md)。V12 16 个原始流、4,000/4,000 个四窗成员分片、官方 1,000 名单、V12/V14/V15 代码包与结果包、R31 全量头、V14/V15 共用 XFinal Test1000 gzip 均在 Windows 重新核对哈希。XFinal 原始候选 8,171,301 B、SHA `4d3cb4ff6660f218a73ea85d5460ad5f5e618bf447abe16aae44d7e7fcf0384b`；不会再运行 V12 或 X 检测器。

Windows 固定 10 张 H600（覆盖五折、40 窗）的纯 CPU 回放，两个学习臂各 2,000 条前截断提案，Cross+XFinal 的 64,000 个浮点特征与归档一致，原折头逐框回放通过。原 R31 全量部署头 SHA `de8913d3781816ebd0369246bd9c7cbafada08d15304b01ab189a5f2dff4fc78`，用两路真实 IR 作证，列顺序为 8 个上下文 + 12 个 R6 + 12 个 R7。V14 的 LocalCredit 头不可替换。**全量头只查部署函数，以上两项成绩来自原折外头；生产不调用评分器。**

准备回归：`python -B -m unittest discover -s tests -p 'test_r32*.py' -v`，[Mac 14/14](evidence/r32_cross/mac-tests.txt)、[Windows 14/14](evidence/r32_cross/windows-tests.txt) 均 `OK`，无跳过。覆盖归档样本、尺寸/分数/类号/顺序拒绝、分片续跑、发布中断、已有候选签收，以及用合成 1,000 图验证三种版本的封包与坏包拒绝。此处产生的测试夹具不是可提交结果。

## 向队友定向获取什么

训练与导出报告位于 Git 提交 `52ce139d5852688437e17dd70fd576b82cb4567f`，`docs/MMD_route2_{rgbir_dfine_L,deimv2l_rgbir_1024}_results.md`，另见 [`R6` 和 `R7` 原 sidecar](evidence/r31_astra/inputs/)及[准入报告](evidence/r32_astra/production_admission.md)。先查已完成的**正式**候选及其原生产证据；合格的每个亲本直接 import，只对另一缺失亲本执行 collect。

| 项 | 远端已知位置、身份及仍待实查项 |
|---|---|
| R6 权重 | `/root/autodl-tmp/dfine_work/run_rgbir_s0/out/best_stg2.pth`，**510575830 B**，`48e2484819d3a431c47a401d34705f3e6ead46979191cfeb13491aae44738b39`。原版 D-FINE-L B，640，`ema.module`，文件内部 last_epoch=49。不能用 last/final。 |
| R7 权重 | `/root/autodl-tmp/deimv2_work/runs/deimv2l_rgbir_fuse_1024/epoch100.pth`，**526462158 B**，`0bacecc1eac8cc2c72ac5b018192ba633d7e344b59dcbce8bb478a5725ff02a6`。DEIMv2-L 1024，last_epoch=99、EMA updates=8800，不接受 Best97 或同名 RGB 文件。 |
| R6 源码 | 原 `Peterande/D-FINE` 的 `dfine_src.tar.gz`，报告 SHA 前缀 `d44c292aa6994743`、台账后缀 `c5e81`；**准确存放路径、字节数、完整 SHA、上游版本（如有）待核实**。原运行根 `/root/autodl-tmp/dfine_work/D-FINE`。需原 `src` 和 `configs` include 树；不接受 DEIM-D-FINE。B 配置 `configs/dfine/custom/dfine_l_rgbir_b8.yml` SHA `b28f1a584ab40a45a5aeb3c3d455fa8004a51ce5ce02a88312aa6bd6f9f54fce`。 |
| R7 源码 | DEIMv2 `f005f50ce565e63f6c298feccb51901a98c3d035` 原 ZIP 已在天选核实（`cb9ad7c7…23e5a9e`）。运行根 `/root/autodl-tmp/deimv2_work/DEIMv2-f005f50ce565e63f6c298feccb51901a98c3d035`。需服务器 `torch._dynamo` 改动的**实际 `.py`、上游相对路径、字节数、完整 SHA**；与原 ZIP 比对，不猜改法。原 `effective_config.yml` SHA `73a7195bab397647b0d7c84197ef7c5b7deb4f4aa1552e24626cf8023925e933`。 |
| 自定义模块、环境 | [已固定的队友文件](../tools/route2_frozen/)中有 `dfine_rgbir.py`、各自模型类、原采集/训练入口及配置；逐文件与队友来源对照，不需要重传相同文件。取原运行机对应 python/torch/torchvision/CUDA、Pillow、NumPy、YAML、原 D-FINE 相关依赖及本地变更/加载路径记录。原报告 torch `2.1.2+cu121`；D-FINE 记录 venv `/root/autodl-tmp/dfine_work/venv`、`faster-coco-eval 1.6.7`。天选现有候选环境 `torch 2.7.1+cu128`, `torchvision 0.22.1+cu128`, NumPy 2.2.6、Pillow 12.3.0、faster-coco-eval 1.8.1。两个环境不等同；不会将 Linux venv 复制到 Windows，也不会宣称已跑通 native parity。 |

新导出只允许正常同名 RGB+IR、FP32、原生 query×class top300，截断/类内 NMS 前、裁剪正面积。一条路线必须先用 8 张固定 Train2000/H600 图对原始行数、类号、顺序和数值做前向准入；预定 `rtol=0`、归一化坐标和分数各 `atol=1e-4`。失败查环境/代码，不用 Test 调阈值。[导出／可复用正式候选的输入契约](evidence/r32_cross/export.md)。既有正式候选要有独立绑定的 producer receipt、原始行及逐图输入/候选哈希索引；不能把已有 H600 导出或 top100 成品升格。队友若使用不同 sidecar 格式，先逐字段核对原始证据，不能事后补写未知断言。

## 规则结论

复核[课程 PDF](跨校竞赛说明.pdf)，SHA `d55bef9b7906fdd002cdfcd3dcfe71cceb7388f83f22d9fea1e30538d4cc84f2`，9 页。附件一 §四（一）pp.4–5「本赛题对算法类型不做严格限制……也可以结合其他机器学习算法」；§八 p.7 限官方训练数据、测试只供自主预测、禁止人工干预和线上 API。H600 是 Train2000 子集；在它上面训练离线头、冻结后只读候选做预测符合上述依据。并非主办方针对该头的专门批复。完整系统保留含 Depth 的 V12 路；公开预训练初始化的依据是用户已确认的项目采用口径（并非赛事逐权重许可）。如出现更高效力的限制，仅停受影响版本。PDF 七（二）写 `resuls.zip`；本次按用户指示及已实际提交的 V12/V14/V15 惯例交付 `results.zip`，不动包内预测。

## Windows 直接收件（队友 SSH 提供后）

在 Windows 项目根 PowerShell 7 操作；Mac 只通过 `ssh -t tianxuan` 进入控制台，不走 Mac 下载中转。`OpenSSH.Client` **Installed**，`C:\Program Files\OpenSSH\{ssh,scp,sftp}.exe`，10.4p1，见[实机输出](evidence/r32_cross/windows_openssh.json)。以下变量由收到的授权信息填入；不在命令行写 password。只访问被授权的主机/端口、精确文件；首次主机指纹和队友/服务商控制台核对，不能跳过 host key。临时登录密码用终端原生提示，禁止复制个人私钥或写入 Git/日志。

```powershell
Set-Location C:/Users/96451/projects/mmd
# $Peer = 实际 user@host；$Port = 实际端口
$hostName=($Peer -split '@')[-1]
Test-NetConnection -ComputerName $hostName -Port $Port -InformationLevel Quiet
ssh.exe -o ForwardAgent=no -o ConnectTimeout=12 -o NumberOfPasswordPrompts=1 -p $Port $Peer 'id -un; uname -srm'
# 优先核实队友报告的现成候选、权重/源文件路径与权限，预训练初始化本体无须再传。
# 无可复用正式候选时，仅拉各自所需权重：
./r32_cross_pull.ps1 -Mode Pull -Peer $Peer -Port $Port -Asset R6
./r32_cross_pull.ps1 -Mode Pull -Peer $Peer -Port $Port -Asset R7
# $r6TarRemote、$patchRemote、各字节数与 SHA 都由原机 stat/sha256sum 实取。
./r32_cross_pull.ps1 -Mode Pull -Peer $Peer -Port $Port -Asset Source -RemotePath $r6TarRemote -ExpectedBytes $tarBytes -ExpectedSha256 $tarSha
./r32_cross_pull.ps1 -Mode Pull -Peer $Peer -Port $Port -Asset Source -RemotePath $patchRemote -ExpectedBytes $patchBytes -ExpectedSha256 $patchSha
```

脚本先在原机 `test -r`、`stat`、`sha256sum`，用 Windows `sftp get -a` 写 `.partial`，天选二次验长及全 SHA 后发布 `runs/ops/r32-cross/assets/<Asset>/<sha>/<filename>`。中断重发同命令；满长坏件隔离后仅重传坏件。候选的 `report.json/index.json/candidates.json.gz` 等按同样方式 `-Asset Candidate` 定向拉取，随后在 Windows 本地依原文件名归到同一来源目录；原始凭证及成功文件不动。服务器不写文件、不改任务。直连确有问题先排查指定端口、出口和认证；无法合理修复时才考虑 Mac 中转。

## 正式启动、恢复与签收

```powershell
$fusion='C:/Users/96451/.conda/envs/fusion/python.exe'
$base='runs/ops/r32-cross'; $b="$base/v16-v17"
$tar="$base/assets/Source/$tarSha/$(Split-Path $r6TarRemote -Leaf)"
$patched="$base/assets/Source/$patchSha/$(Split-Path $patchRemote -Leaf)"
# $patchTarget 是实取的相对 engine/.../*.py 路径。每个已验候选可分别加
# --r6-import DIR --r6-report-sha256 SHA 和/或 --r7-import DIR --r7-report-sha256 SHA。
& $fusion -B r32_cross_job.py build --r6-archive $tar --r6-archive-sha256 $tarSha --r7-patch $patched --r7-patch-sha256 $patchSha --r7-patch-target $patchTarget
if($LASTEXITCODE){throw 'Preflight failed'}
$plan="$b/plan.json"; $digest=(Get-FileHash $plan).Hash.ToLowerInvariant()
./r32_cross_windows.ps1 -Mode Start -Attempt native-01 -Plan $plan -Sha256 $digest -Minutes 120 -AuthorizeProduction
./r32_cross_windows.ps1 -Mode Wait -Attempt native-01
```

可用 `-Mode Status` 定向查看，断开控制连接不影响本地计划任务（用户须保持登录）。[CPU-only 启动器实测](evidence/r32_cross/launcher-cpu-01/process.json)：子进程退出 0，Job Object 清理后活动进程 0。正式运行使用共享 GPU mutex、占用检查、单任务文件锁、分阶段独立日志/退出码；自动连续执行两来源和 CPU finish。故障看 `$base/attempts/native-01/{failure.txt,各阶段/stderr.log,各阶段/process.json}`；查明原因后以**同一 plan**、`-Attempt native-02` 重启。每个亲本成功时存 SHA 凭据；逐图分片可续，完整候选仅验读。若部署代码确需修订，保留原 plan、日志、完整候选与部分产物，由来源绑定判定可否迁移；不要删除缓存或重跑整批。学习式受实质阻塞时 `build --fixed-only`，新 plan 在 `$base/fixed-cross/plan.json`，共享已准入亲本，仅 V18。不得依据 Test 结果选版本。

Windows 完成且正式任务退出 0 后，从 Mac 项目根执行（仅传报告及提交包）：

```bash
cd /Users/hualaiwu/Documents/mmd
b=runs/ops/r32-cross/v16-v17
mkdir -p "$b/delivery"
scp "tianxuan:C:/Users/96451/projects/mmd/$b/plan.json" "tianxuan:C:/Users/96451/projects/mmd/$b/assets.json" "$b/"
for v in V16 V17; do
  mkdir -p "$b/delivery/$v"
  for n in results.zip project_version.zip final_validation.json; do
    scp "tianxuan:C:/Users/96451/projects/mmd/$b/delivery/$v/$n" "$b/delivery/$v/$n" || exit 1
  done
  /opt/homebrew/anaconda3/bin/python -B r32_cross_package.py verify --version "$v" --delivery-root "$b/delivery" --freeze "$b/plan.json" --asset-manifest "$b/assets.json" || exit 1
done
```

以上为**未来**的交付目录，不是已存在的结果。签收器对 Windows/Mac 文件大小、SHA、ZIP CRC、代码清单、版本配对、官方 1,000 个同名文件、六列、类 0–11、坐标和分数、每图不超过 100 框做验证。仅交付人工上传；不消耗平台次数。
