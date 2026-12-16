# Z-ROI v1 单次续跑｜ENGINEERING_STOP

北京时间 2026-12-16 20:01:40 终态。原 FIFO 使用独立 systemd 服务，未抢占作业、未改变长训 hold。唯一科研代码改动是将 Resize 尺寸按元组比较；[执行提交](https://github.com/luqie0106/multimodal-object-detection/blob/4d1289e566f87723c275d7bc8b5ede38ba47f2e3/research/z_roi/execute/forward.py) 保留 F₀/K/Z 和所有门。[首轮失败](RESULT.md) 单独保存。没有额外整图前向、没有 H600/Test1000、没有训练或生产；不再重跑。

- 首 8 图原输入张量完全一致；归档 FP32 post 最大误差 0。
- 首 32 个有路由图、64 次真实前向，资源准入通过，计入实际总数。
- 700 图完整覆盖，681 图触发，1362 次独立裁片前向；原整图输出复用。两臂所有原生候选与拒绝理由纳入账本。

工程原因：`RuntimeError('score exited 1, see score.log')`。以完整评分是否封存为准，不补报未执行指标、不擅自重跑。

## 累计资源与资产

| 项目 | 续跑实测 | 含首次失败累计／原上限 |
|---|---:|---:|
| CPU 核秒 | 133.192279 | 138.421279 / 1440 |
| GPU 持锁秒 | 113.615048 | 116.150014 / 900 |
| 服务墙钟秒 | 118.359849 | 125.208874 / 1800 |
| 主存峰值 GiB | 2.34589 | 2.34589 / 8 |
| CUDA reserved 峰值 GiB | 0.43945 | 上限 4 |
| 新增磁盘 MiB | 24.70703 | 25.17578 / 1024 |
| Swap／真实退出码 | 0 / 1 | 首轮 0 / 1 |

累计账对首轮按略高的 systemd 5.229 核秒、6.849 墙秒及实际 2.534965 秒 GPU 持锁扣减。

- [续跑身份核验](evidence-resume/resume.json) 和 [原 FIFO 登记](evidence-resume/queue.json)；[内部资源回执](evidence-resume/complete.json) 与 [真实 systemd 退出回执](evidence-resume/service.json) 相互核验。
- 天选 `~/projects/mmd/runs/research/z-roi-b700-20261216a-resume`，完整行级资产未推 GitHub。固定资源回执内含内容 SHA256：

  - `resume.json`: `b004c5c8c00d5df9b2725b4f58e42fcf0545e48085a60278e704f92abfa35227`
  - `identity.json`: `df220ab54735662189f7150187472c256555e3d91f21eba9f7c2ed3f40a30125`
  - `windows.json`: `6151413003bdd12b29b7d47504985eb985f061c09f4fe856472f9264e9890b29`
  - `parity.json`: `551eb697815a1e8c6fe3f7c875ef424b497e81a3bb4372054795b2f41c8c14ce`
  - `admission.json`: `2b2e823a8cd1db9eb1bd424858eb62fdcf3adcfd289fe47c92f40f8c6df276a1`
  - `forward.json`: `6281cbc66815f5a173aa28b166ac6b409ec5dcb1d54039f2702110b0f9a4b022`
  - `crops.jsonl.gz`: `254a259369458fa3fcf39ba25d95e88c82db7813c474ed398d91f7dc01be6033`
  - `stages.json`: `364efe459cc118e4a650d836b5ec643fc467bed6c00b7a0a5c0cd8f20b86407e`

## 失败字段的只读归因

[正式评分失败栈](evidence-resume/score.txt) 的联合身份断言没有区分 NMS/F 与 WBF 两个操作数。后续只读探针在 score 的原 Python 环境中，使用相同的封存 B700 文件和顺序，未读取任何标注，也未算任何 AP，分解了该断言。第一失败为 B700 第 1 图 `003299`：

- 历史 F 是同一份 R19 原生行（SHA256 `75abddeb667e48ec0f2065b59aae091b17f530c2e5cbe535092d7d3c433f0ddc`）。该图 300 原生行，原 .001/NMS .70 后的 227 行在两个实现间逐行相同，不是模型、原生候选、NMS、类别或身份错位。
- 失败字段在 WBF 第一席。它由同一组三源成员 `R0[0], D[0], F[0]` 构成，类别 2、分数 0.9587515354156494 完全一致。同一行重建的归一化 `cx,cy,w,h` 相对历史值变化为 `+2.98023223877e-8, +2.98023223877e-8, +5.96046447754e-8, −5.96046447754e-8`。100 个 Top100 行中，精确行集合各有 34 条无法直接相等；不据此认定 34 个几何结果在科学上都改变。
- 本次 CPU score 误沿用推理环境 fusion（NumPy 2.2.6 / ensemble-boxes 1.0.9）。RF2 历史基准资产实际 CPU 调用的是原 prodenv（NumPy 1.26.4 / ensemble-boxes 1.0.11）。原作业日志的 argv 记录在 `runs/research/rf2-a-to-f-20261216a/run.jsonl`。将首图身份探针原样改由该环境调用后，227 条 F NMS 和 100 席 WBF 锚点均精确相等。这支持环境不一致，而非资产损坏；不归因于任一个库版本的单独作用，也未声称余下 699 图已重新核验。
- 只读身份探针两个有效解释过程分别用 4.21、4.40 核秒，未启动正式服务；含一次导入自检及轻量源码读取保守预留 12 核秒和 30 秒后，原额度余 CPU ≥1,289.58 核秒、服务墙钟 ≥1,644.79 秒（按该资源余量估计）。如获单独授权，仅使用原 CPU prodenv 和已封存裁片流，从评分入口重接，保留全部 700 图逐行精确门，**不新增 GPU 前向、不改容差、模型、取景、评分或科学门**。当前未执行，不对 K/Z 的科研方向作结论。
