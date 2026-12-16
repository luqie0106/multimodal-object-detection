# Z-ROI v1 首次执行回执｜ENGINEERING_STOP

**没有科研结果。** 2026-12-16 北京时间 19:55，原 FIFO 在 SIB-0、E-SIDE 恢复生产终态后，调用独立的 `mmd-z-roi-b700-20261216a.service`。按 [1db42c4](PROTOCOL.md) 原门执行，部署 [90b01c68](execute/forward.py)。从封存的身份和 B700 无标签元数据成功得到窗口，700 图中 681 图触发，计划 K/Z 各 681 次，窗口未重复；实际整图和裁片检测器前向都是 0，也未打开标注进行评分。未读取 H600/Test1000，不生成生产物，不修改 main 或历史权重；RF Full、Dense 仍按原 hold。

## 根因及证据

原 YAML 中 Resize 的宽高写作 YAML 序列 `[1024,1024]`。在初始化后，天选现有部署的 `engine/core/yaml_config.py` 中 `YAMLConfig.reset_cfg()` 第 179–198 行对训练及验证 Resize 都赋值为 `(input_size[0], input_size[1])`。因此 Z-ROI 包装层在读取同一个现有配置后，用 `cfgops[0]['size']==[1024,1024]` 比较元组与列表，误报身份不符。这不是模型分辨率变化。已封存的 G 配对原生 [export.py](https://github.com/luqie0106/multimodal-object-detection/blob/c4a22ab4846fd0f752a6faa859135b110ecdab92/research/native_information_r2/execute_paired/export.py) 对同一位置用 `tuple(...)==(1024,1024)`。

最小修复建议为将这一个判断改作 `tuple(cfgops[0]['size']) == (1024,1024)`。应继续检查 dtype、scale、归一化，不能绕过首8图张量/归档 post 一致性、首32路由图的实际资源准入或任何科学门。**未应用修复、未重试，等待负责人授权**。若批准单次恢复，优先复用原窗口表和身份清单、匹配 SHA 及文件 stat；先前失败消耗扣减累计预算，不覆盖本回执。

## 资源与接管

| 项目 | 实际 |
|---|---:|
| 正式累计 CPU | 5.192282 核秒；systemd 计入启动/退出后 5.229 秒 |
| GPU 持锁 | 2.534965 秒，0 次模型前向 |
| 服务墙钟 | 6.802350 秒；systemd 计时 6.849 秒 |
| 内存峰值 | 1,199,529,984 B（≈1.117 GiB） |
| CUDA reserved | 未测；在建立模型与转移权重前退出 |
| 新增磁盘 | 491,520 B（正式服务前后已保存输出与源部署规模） |
| Swap / 实际退出码 | 0 B / 1 |

独立服务确实执行并返回 1。原 FIFO 把外包装标记为终态，未重新启动任务；以服务回执为真实状态，不将队列的 done 解释为计算成功。另有一次未进入 FIFO 的 Python 隔离标志导入错误已保留；修正 dispatcher 的 sibling import 后才完成部署，不属于第二次模型尝试。

- 天选资产目录：`~/projects/mmd/runs/research/z-roi-b700-20261216a`。
- 只读身份 [complete.json](evidence-first-attempt/complete.json) 内含资产 SHA；窗口 `windows.json` SHA256 `6151413003bdd12b29b7d47504985eb985f061c09f4fe856472f9264e9890b29`；目录内保留原始文件，不提交具体窗口或预测到 Git。
- [服务回执](evidence-first-attempt/service.json)、[阶段回执](evidence-first-attempt/stages.json)、[失败栈](evidence-first-attempt/forward.txt)、[队列回执](evidence-first-attempt/queue.json)。
