# 教师辅助 Hungarian 匹配：P0 机会诊断结案

**裁决 C：当前成熟学生的实际改配空间过小，停止本机制，不建议正式配对训练。** 未启动任何训练，没有新增 H600 AP 或线上收益结论。此前响应/定位 KD 与冻结 DN 精修负向实验保持结案。

## 实际路径和资产

读取 origin/main `72e91ff` 的 AGENTS.md；参考 route2-teammate `ca158d4d7811faedcfbefe5a14c976d01104a89f` 指定报告，没有重新进行论文调研。

独立分支 `research/teacher-matching-20261210`。新增脚本 `research/teacher_matching/diagnose.py`，初始提交 `332c266`，随后修复 RGB ArmDetector 必需的 `ir=None` 实参。实际成功执行脚本 SHA256 `a223b9e9c5b732da94d6fb29d55f3bfb24512d01b24a35b15721b077cc7e7d64`。

TX 执行目录 `/home/luqie/projects/mmd/runs/ops/teacher-matching-20261210/source`，复用已有 `deploy-formal-ca0979d` 的运行模块，基底提交 `ca0979de64fbc0b99cc4e6d049d4bc228dbf68c3`，补充本轮独立脚本。并未以 Git 推送代替部署确认。Mac 和 TX 原工作区的既有修改均保留。

- 学生：RGB Final60 EMA，`runs/ops/rpsb-train-20261208/rgb-60/final-ema.pth`，SHA256 `20c9039fcb23301f96a09cf732021dc6320163c7b8f7eaf26fae11874b4077e1`，实际严格加载 EMA 参数。
- 教师：复用 `runs/ops/heterogeneous-kd-20261210/full-cache-c4e3791/{C4,ECDet}`。manifest SHA 分别为 `8393077b51b5c0b9ed10068b858ec0e554c2f1292c01ce750041e301a47628a7`、`44a0acbf455bf03ac815994e9768461733b4ce12bd9c0f6e88f4ba3355b7f3e7`。教师身份、类别、原始查询与无效框过滤均复用已有 reader。
- Train1400 标注 SHA256 `c5447da8e96a149a91bf7fd6007258b99fa7ba01e26193ce26f785dd50b1c694`。固定种子 `20261210` 对 manifest 索引做一次随机排列，先取64，再扩至512，先前输出逐图复用。样本覆盖全部12类，但 tricycle 仅5 GT，不能对稀有类单独作强结论。
- 同图同视图：原生 loader 的确定性 square1024 RGB，逐图与两个缓存的 RGB 像素 SHA 一致；原生 GT 坐标变换；BF16、冻结模型 eval、无 DN/随机增强。本轮只诊断冻结eval返回的主预测查询；未诊断训练态aux、多层匹配union或DN查询，结论不外推到其他增强视图或这些未测路径。
- 原生 matcher epoch99，实际启用 epoch83 后代价 `−p(class|query) × IoU(query,GT)^4`，直接截取原生 solver 接收到的矩阵，没有重写代价。matcher SHA256 `1e53f31e94b5d66934cb3b41602e72ab8ca854038cad48eec8bcb02f05581084`；criterion SHA256 `23f21500fba49b5bf26c7d165a109270d0832ce10a6eea4083f4174569730141`。criterion 未修改或用于训练。

## 诊断条件

每教师先独立以同类别、IoU≥.50 候选做全局一对一 GT 匹配，逐 GT 选择实际 GT IoU 更好的教师，不跨模型比较置信度。可信优势定义为教师 IoU≥.75 且领先学生原生匹配框≥.05。这是固定诊断条件，不声称最优。

令每图 `s=median(abs(C_native[assigned_query,GT]))`，只考察 `epsilon=.01s/.05s` 两档。备选 Query 满足原生代价不超过该 GT 原分配代价加 epsilon。只有可信教师优势和备选同时存在的 GT 才接受提示。

提示代价为 `C' = C − epsilon × IoU(query,teacher)`，仅作用于上述列的近代价 entries，其他 entries 不变。每图重跑完整 Hungarian，保留所有 GT 的全局一对一约束；不独立为每个 GT 选择 Query，也不添加任何教师损失。统计所有 GT 的变更及连带退化。

## 结果

| 统计 | 64图 / 530 GT | 512图 / 3,622 GT |
|---|---:|---:|
| 可信教师定位优势 | 45 (8.49%) | 374 (10.33%) |
| 优势且有1%近代价备选 | 0 | 4 (0.110%) |
| 优势且有5%近代价备选 | 1 (0.189%) | 7 (0.193%) |
| 1%条件真实全局改配 | 0 | 0 |
| 5%条件真实全局改配 | 0 | 0 |
| 改配后正向 IoU / 负向 IoU | 0 / 0 | 0 / 0 |
| 其他 GT 连带改配 / 退化 | 0 / 0 | 0 / 0 |

没有发生改配，因此改配群体的平均 IoU、分类概率及代价变化为 **不适用**；全样本总变化为0，不能描述成“已验证改配质量安全”。此前86.9862%静态教师共识覆盖率不参与机会推断。

5%近代价机会仅在6张图、4类中出现：person 4、animal 1、seat 1、light 1。1%分别为person 2、animal 1、seat 1。逐 GT 小型补充见 `near-opportunities-compact.json`：

- 其中1个 animal GT 原生及所有备选 GT IoU 均为0，无可利用的学生定位候选。
- 有1个 person 的备选 GT IoU 从.6050升至.6934，但更远离教师（相似度.6920→.6135），教师提示不会指向这个局部更优框。
- 有1个 light 的备选更接近教师，但 GT IoU 略降（.743163→.742849）。
- 只有2个 GT 存在同时更接近教师且 GT IoU 增加超过1e-4的局部备选；这仍不是可用的全局改配或训练收益。该补充只是解释已有7个机会，没有改变条件或再搜权重。

原始逐图 cost、Query、GT、教师框和原生分配均保留在 TX。无须重新执行前向即可复核或分析现有结果。

## 成本、故障和科研裁决

64图/新增448图 forward GPU event 分别4.715821 / 25.042250秒，总计 **29.758071 GPU秒**；collection wall 14.251745 / 70.013286秒，总计84.265031秒；collection process CPU 14.410751 / 79.776363秒，总计94.187113秒。两次CPU分析0.073574 / 0.572319秒；这些口径不包含Python导入、网络传输和失败初始化的全部开销。成功全进程 `/usr/bin/time -v` 实测：64图 user14.55s/sys2.31s/wall15.80s，新增448图 user76.90s/sys5.84s/wall72.07s；合计CPU99.60s、wall87.87s（包括导入和主CPU分析，不含独立补充分析、传输和首次失败）。日志留在执行目录。峰值CUDA reserved 559,939,584 bytes（约534 MiB）。共享 GPU lock 在每次执行期间持有并已释放。

一次前向调用前接口错误退出（缺少 `ir`），修正后只重跑未完成路径；失败日志 `sample.stderr.log` 保留。整仓38MB传输遇到网络停滞，已停止并改为复制远端既有部署及上传小脚本；未安装依赖、未生成教师缓存。

科学决策：有教师优势并不等于有成熟学生近代价的可用备选。512图中可信教师优势374个，满足近代价条件仅4/7个，真实全局改配为0，干预空间不足以支持新的训练投入。停止该固定视图成熟学生匹配提示路线，不扩大权重、门槛或教师策略搜索；不提出正式配对训练合同。冻结eval诊断并未覆盖训练态DN/增强，但没有足够当前证据支持为此另建采集路线。GT IoU 仅为机制诊断，无AP收益结论。

## 产物和复核

- 紧凑证据：`docs/evidence/teacher_matching_20261210/{summary.json,collection-64.json,collection-512.json,near-opportunities-compact.json}`。
- 大型逐图资产及逐GT JSONL：TX `/home/luqie/projects/mmd/runs/research/teacher-matching-20261210/sample/`，不提交Git。
- 日志及实际源码：TX `/home/luqie/projects/mmd/runs/ops/teacher-matching-20261210/`。
- 只做CPU重分析：在上述source目录以已有 `.r45-envs/ltdetr/bin/python -B -m research.teacher_matching.diagnose --analyze-only --out /home/luqie/projects/mmd/runs/research/teacher-matching-20261210/sample`；可加 `CUDA_VISIBLE_DEVICES=`。

P0 已结案并先行保存；P1 按后续独立报告记录，不能反过来改变本裁决。
