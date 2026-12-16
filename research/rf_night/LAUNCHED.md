# RF2 A→F｜已授权接管，不是终点

负责人于 2026-12-16 明确批准 [冻结协议 b6c98b0](https://github.com/luqie0106/multimodal-object-detection/blob/b6c98b058103a0168a97daa9a05a1e5ad7362500/research/rf_night/PROTOCOL.md) 的 A→F 条件化训练。V-STRIP 正式计算终止并释放资源后立即启动，不等示例夜间起点。F 只有 A 全门通过且预算、资源及数据许可均满足才启动。无 Full 导出、SAM 或任何生产权限。

- 天选服务 `mmd-rf2-a-to-f-20261216a.service`，InvocationID `c4ad4c4462b8462b8f257be12c44f572`。15:25:21 北京时间接管，Linger=yes。四物理核 2–5，数值计算两线程、两 loader、B700 评分单核；A cgroup 9 GiB，无 swap；持久日志和共享锁。源 `af2e77b3fa1276154eba1d060e4e665cf70e7624`，部署文件 SHA 全部验证。[接管回执](evidence/launch.txt)。
- B700 基线通过：种子 0 单模 35.02847951%，原三族池 43.30130565%，CPU 仅 20.176s、出口 0。15:25:42 真实持锁并训练，独立官方初始化 seed1，88 warmup、100 轮时钟截连续 e50/2,200 边界。各阶段训练、导出、评分、停走由同一服务管理。
- [160 微批准入](evidence/admission.txt)：15 次实际 AdamW 与 EMA，峰值 reserved 2,504 MiB，整服务峰约 4.58 GiB，外推训练 5,222.67s、CPU 含后续预留 7,860.94s，均在 A 上限内。5 次 AMP 跳步按冻结协议不补。此时工作尚在训练，不代表 seed 效果通过。
- 天选资产根 `~/projects/mmd/runs/research/rf2-a-to-f-20261216a/`，过程见 `run.jsonl`、`A-train.log`，正式判决仅取后续 `result.json` 及 `terminal` 事件。禁止用 systemd 运行期的 Result=success 当完成。监控只读：`ssh tx 'tail -n 20 ~/projects/mmd/runs/research/rf2-a-to-f-20261216a/run.jsonl'`。
- A 评估只处理 B700；无 H600/Test1000 数据读取。若 F 放行，从合法 Train2000 训练清单重新独立初始化，相关图只作训练样本；无 H600 独立验证。历史资产与 main 不动。
