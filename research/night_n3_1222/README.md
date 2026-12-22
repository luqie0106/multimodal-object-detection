# RepPoints N3、C/O 与条件 T/S：训练和恢复入口

本实现固定 [7ec041f2 合同](https://github.com/luqie0106/multimodal-object-detection/blob/7ec041f276bdeb7dacb36f5e5fa5d9de66e3e40b/research/cli_n3_1222/CONTRACT.md) 与最新 N3a/条件N3b 授权。两阶段各 5600 真更新，真实 batch2 FP32。一组在同一次冻结特征、旧初始九点与匹配上训练互不依赖的参数：A 训共享分类和 O 精修，C 沿未改 donor 精修；B 只用签名 C Final EMA 分类，T/S 从同一未训练 donor 精修出发，不续 O。SGD、EMA .99、轴权和日程严格冻结。训练仅 Train1400 带标签；H600 只从固定图片清单盲导。未变 #250、不读 Test1000。

## 实机 CPU 已验证（不等于 GPU 或正式）

- A1 同画布真实双图，各 6/2 GT、32/20 正分派，分类/精修均真正更新，且任一路损失对另一路的参数梯度无依赖。顺手核同一图旧真实 RepPoints 原生输出在共享入口里逐行 100/100 精确，未读 H600 标签。CPU 43.66 秒，峰 RSS 1.85 GiB。
- A2 新 PID 由独立核验步一续到真实步二，后一图翻转正确；66/110 正分派。C/O 同一图的逐源位、类别、分数和初始框均一致，各自输出与 `before_native` 进入独立盲封。CPU 38.17 秒，峰 RSS 1.71 GiB。初始 1400 张元数据均为 16:9，分别 100 张 360×640 与 1300 张 1080×1920；固定原变换皆到 750×1333、pad 768×1344，真实数据无需伪造异画布试验。
- [A1/A2、CPU独立恢复及原生回执](evidence/n3a-cpu.json)。[B1/B2 CPU回执](evidence/n3b-cpu.json)：固定继承此前临时 C 步二，两批实际 228 个非方框正例全部作真换轴，逐例边际一致，T/S 实际梯度与更新不同；独立 PID 恢复到步二后再盲导同图。此为工程证据，不代表正式 C Final，也不能作正式启动许可。

## 训练、产物和 R5 接续

科学核心 `rp9_core.py`；CPU资格 `n3_engine.py`；正式/短 CUDA 入口 `n3-formal-v5.py`/`r5-entry-v5.sh`，生成器 `r5-spec-v5.py` 不写队列。mode 分开、真实正式组 attempt 单独封存。生成 seed 46 PCG64 的 8 轮及同步翻转，按原 bboxes MaxIoU 规则得同目标、同锚；真实零 IoU 最大值并列直接保护失败，不重写匹配。法律范围内的暂停进原 R5，完全没有时限停止或 PSI/温度。

- 每个正式阶段逐代原子独立验读，R5 通过 `fit-rolling.json` / `export-rolling.json` 绑定 active token、step、真实 generation 的 bytes/SHA。手工续训也必须有完整的 committed fit pointer；已有 arm 不能另从亲本重做。
- CUDA scratch 与正式组均只在首次实际 optimizer 更新处检查。若受生产或 N1/N2 优先约束，应留本 attempt 的 0 更新/exit76/实际 token 持久收据；更晚追加必须是新任务ID和新目录，并有可核前次真零步退让、释放与准备 spec，不能 `q retry` 抢旧队位。不抢停真正开始后阶段，不在导出时人为插新的限时决策。
- CPU一图的 C/O 和 T/S 盲封各有 4,792 条相同位置/类别/分数/初始框的预筛行，均100/100最终 native 行；精修坐标确实分别改变2,268及1,591行，说明共分类不是共输出。这里是存量分片读回，不是正式H600 AP。
- 每组成功 terminal 是 `formal/<phase>/attempt-rNN/gpu-terminal.json`，同体稳定 summary `formal/<phase>/gpu-terminal.json`，另有按臂 `formal/<arm>/export/export-complete.json` 和 600 个 gzip 各自 SHA。`before_native` 记录每层 Top1000 已共享分类位置，后续 `.05`、裁边、有效框、类 NMS 与 Top100 分开；provenance 中初始/精修是绝对原图像素未裁边，最终 `rows` 则已裁边。逐框归因和成熟池另独立实施。
- `formal-fixture.py` 在研究盘临时目录通过缺许可、spec变动、真实先前零步记录才准新attempt、已有提交拒绝等解析检查；不是实际 R5 重启或优先竞态认证。真实所有启动据实际队列、资源、权限和独立审查，未登记任何 N3 队列。

已验证的入口侧解析结果见 [guarded-attempt fixture](evidence/guarded-attempt-fixture-v4.json)。scratch 若曾零步退让，正式 R5 spec 必须用 `--scratch-task-id` 明确已成功的实际派代，而不是依赖旧失败行；入口重新核对 canonical 成功 scratch receipt 和依赖。

B 的入口除验证本次 A 正式训练终态、C Final SHA 与机器许可，还复核科学收据是明确的 `ALLOW_CONDITIONALLY` / true、unknown 整数为0，且绑定同一 A 终态。HOLD、WAIT、STOP、缺失与不同父项均不得触发。从未用本地合成许可登记 R5。见[已验证的负对照入口](evidence/guarded-attempt-fixture-v5.json)。
