# R31/R32 跨设备近并列准入与正式生产

**V16/V17 已完成正式生产和 Mac 签收。** 交付后队长回报正式成绩：V16 **59.1%**、V17 **58.7%**；V16 已冻结为最新生产基准。H600 历史折外结果分别为 59.432479% / 59.316770%。阶段结论见[最终结案报告](MMD_R31_R32_final_report.md)；下文保留提交前的生产与签收记录。

Mac 交付目录：`/Users/hualaiwu/Documents/mmd/runs/ops/r32-cross/v16-v17/delivery/`。同一行目录内的结果包与代码包配对使用。

| 目录/文件 | 字节 | SHA-256 |
|---|---:|---|
| `V16/results.zip` | 2,499,990 | `c7edb120b20e073ddf711beb821fddd668fde24b49a666bc78e212123120160d` |
| `V16/project_version.zip` | 6,699,271 | `e07cc97d7af53fa286b5425719a58211619d4d2eaaf0ea3c4ee339aacc03fd0a` |
| `V17/results.zip` | 2,499,890 | `a885ac24aaabf4043709a42a32040f5a0d089780120b1b285630fdc04db3be6f` |
| `V17/project_version.zip` | 6,625,224 | `da6e60846b6c1b081ecf5cdd06262f8c334471f8a66eaad821c7eb5dec62b3dd` |

[Windows 主任务与各阶段退出记录](evidence/r32_cross/delivery/production-07.json)：`parity-both` 签认已完成的八图记录，R6、R7 各执行一次正式 Test1000 导出，`finish` 完成 CPU 融合与封包。四阶段退出码均 0，进程树清理后活动进程均 0。两版代码包中记录了相同的原始候选 SHA：R6 `9feea8f61a3e64e83419f99c4e1098153120c994a354985577c614e7486cec97`，R7 `d27bba3ad45691be713c41f9f4f72e6ddd48d1ddb9d41be43efedcfde1573578`。V16 另外复用 V14/V15 的 XFinal，V17 不含 X。原 V12 全四窗成员均复用。

[Windows 字节清单](evidence/r32_cross/delivery/windows-hashes.json)与 Mac [V16](evidence/r32_cross/delivery/V16-mac.json) / [V17](evidence/r32_cross/delivery/V17-mac.json) 签收相符。每版 1,000 个对应官方文件名的 TXT、100,000 个框，类别、规范坐标、有限分数和每图最多 100 框均合规。结果及代码 ZIP CRC 通过；V16/V17 代码包分别 720/712 个成员，已核验内部文件清单、配置、源码及对应部署头。生产 plan SHA `52034d27913e51050ebad613d1e42cfceeeac2dd99b29e229dc4f655b0b0d525`。没有平台上传、调参或测试集评分，本轮结案。

## 判定变更的范围

旧准入以固定 H600 分割的第 `0,75,150,225,300,375,450,525` 张为证，要求每图原始行数相等、行内类号相同、排名严格相同，四个归一化坐标和置信度的 `rtol=0`、`atol=1e-4`。旧失败记录保留在 [R6](evidence/r32_cross/native-05/) 和 [R7](evidence/r32_cross/native-r7-02/)。第一次针对失败图的单图诊断，分别定位到归档排名 226/227 和 208/209 两处极接近的置信度交换，见[原始诊断](evidence/r32_cross/diagnosis/)。

用户授权修改**跨设备判定**。数值容差、类号、框数、检测器及 Test 原生输出均保持原约定。正常同行匹配失败时，只有能证明同类一对一身份且有近并列分数证据的局部错位才可接受；不能靠重排候选蒙混过关，也不能在真实推理中改写顺序。两个亲本仍分别跑完上述全部八张，保存实际行哈希、交换位置、两侧分差及匹配后最大误差。

按用户最终决定，下游 NMS、WBF、RealCredit 的合理浮点差异、排名及保留集合差异不阻断生产。沿用已通过的 [H600 部署特征回放](evidence/r32_cross/fusion.md)，不再设下游逐框复刻门槛。实际生产仍使用原生行顺序、原 NMS .70、WBF .75、有效前 200、原全量头及最终 top100。无需重算 AP。

## 固定 8 图实测与生产决定

[逐图交换位置、两侧分数差、匹配后最大误差和超限原始行](evidence/r32_cross/production-admission/all-eight-summary.json)；原始比较凭据：[R6](evidence/r32_cross/production-admission/R6.json)、[R7](evidence/r32_cross/production-admission/R7.json)。全部 **4,765 行**在候选数量、同类框身份上可对应。原 H600 接口按其正常像素/归一化变换运行，加载已核验 SHA 的 EMA 和模型源码。

| 亲本 | 固定样本与排名交换 | `atol=1e-4` 实测 | 生产决定 |
|---|---|---|---|
| R6 | 8 图，2,400 行，5 对近并列交换 | 全部通过 | 准入 |
| R7 | 8 图，2,365 行，11 对近并列交换 | 2,364 行通过，1 行框高差 0.0001440684 | 依用户最终口径准入，保留原始 `passed:false` |

R7 唯一超限行为 `shuming_440_00000022.png` 第 179 位（0 基），类 8、对应排名未变，参考高度 `0.4919484174`、实际高度 `0.4918043490`；分数 `0.0058282209` 对 `0.0058274190`。未将它误写为交换，未调整 `1e-4` 以便通过。没有观察到模型身份、坐标体系、类别或输入通道的系统性异常。复用已完成的八图前向，不重跑它们来改变结论。实际 Test 输出保留每个设备原始 postprocessor 的顺序。
