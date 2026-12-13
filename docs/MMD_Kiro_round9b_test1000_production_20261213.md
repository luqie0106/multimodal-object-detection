# N2 五包 Test1000 有界生产验证

唯一对照：P13-swap3 + SAM33 + Agree20（用户回报 61.2%，锚点 ZIP SHA 前缀 `d05dc4d4adef`）。H600 科研裁决不变。本批仅为离线比赛生产验证，未读取测试标签、无人工编辑、无训练、无代提交。

原 1,000 份 TXT 逐字节重放通过。固定 S0 + 0.33 × (S2 − S0)，S2 半步与逐边 10% 门控不变；固定类别、阶段结束时的候选集合、旧 Agree20 置信度和排序。只替换几何证据，不运行检测器，不拟合、不扫参。原提示银行及旧几何匹配校验通过。

一次共享提取覆盖 1,000 张和 99,978 个框，逐框 12 种估计及状态保留在天选。未改动的整图精确复用了 99,978 个视图-提示行，其余同图同视图的精确重复提示共用解码；每个参与视图仅编码一次。累计 7,928 次图像视图编码、1,081,338 个实际解码提示。GPU 阶段 3390.05 秒（56.50 分钟），峰值 reserved 3742 MiB，预算上限 90 分钟。首次 CPU 准入误比较规则说明字段，修正后锚包字节级重放通过，没有重复任何 GPU 工作。

| 配方 | 相对锚包坐标变化行（8 位小数） | SHA-256 | 榜分（用户回报） |
| --- | ---: | --- | --- |
| full_prompt | 9,996 | `7312aafd95b121606d3c87d9e30abe32a01ce696c5b97e1d8b8b4531ad95f2bf` | 61.2% |
| full_flip | 81,943 | `a4a3de2b1a9e1185f945aeac66ff42c58a07b3e4c7d58d6b56a8bc797a2f5b1b` | 61.2% |
| tile_orig | 89,448 | `fb5fb793cbfed5843671daba34be3716904cb83a61db5ca7a38e8357409d9e76` | 61.0% |
| tile_prompt | 89,576 | `85b3711bb0687e1de44a2e161948d358ce6ed8dbda0373803e4100ec0a12de1c` | 61.0% |
| all | 83,347 | `8584b44add9563a125441869e8e35a1b064ce19dbe8ff85b1add0b74ab78e650` | 61.0% |

五包均含 1,000 份平铺 TXT，类别、分数及行身份按锚包核验，Mac ZIP SHA/CRC 通过。Mac 路径：`~/Documents/mmd/runs/production/n2-test1000-20261213/delivery/`。各包在不同子目录，原两份 61.2% 与回退资产均未改动。

[冻结配方](evidence/kiro-round9b-20261213/n2-test1000-production/freeze.json) · [GPU 回执](evidence/kiro-round9b-20261213/n2-test1000-production/gpu.json) · [验收与状态计数](evidence/kiro-round9b-20261213/n2-test1000-production/delivery.json) · [Mac 同步回执](evidence/kiro-round9b-20261213/n2-test1000-production/finalize.json)。

**线上回报（北京时间 17:17）：** 整图多提示和镜像并列 61.2%；两种切片与全视图均为 61.0%，低于锚包 0.2 pp。平台显示成绩没有突破，不据此断言同分配方等效。保留原锚包和 RPSB 同分备选，本批结束，不追加实验。H600 科研裁决不变。[线上回执](evidence/kiro-round9b-20261213/n2-test1000-production/online.json)。
