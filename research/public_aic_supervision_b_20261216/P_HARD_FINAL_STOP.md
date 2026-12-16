# P-hard 结案｜唯一兼容恢复在 C 池精确锚点处工程停止

**工程停止，不作科学裁决。** 负责人批准的唯一恢复以 `b5b13086abfdebf4786214170e58f6e9a0682d5d` 进入原 FIFO（任务 `p-hard-20261216a-pickle-resume`），天选独立服务 `mmd-p-hard-20261216a-pickle-resume.service` 接管，退出码 **1**。FIFO wrapper 收妥回执的退出 0 不表示工程准入或实验成功。没有 GPU 持锁、更新、P-hard 新权重、B700 新臂 AP、生产或迁移。

- 这次唯一改动的旧 C pickle 局部精确 `_frombuffer` 兼容已正常反序列化。NumPy 1.26.4、ensemble-boxes 1.0.11、原 WBF/E05 模块哈希和 B700 顺序未变；历史原 pickle 未重写。第一阶段 F₀ 的 700 图单模／三族重放逐行及原正式 AP 检查完成，随后 C 的第一个异常为 B700 stem **`003299`**，原生池重放与同一封存 C 输出的原坐标／分数／类别／顺序联合相等断言失败。该断言没有指出哪个字段或差异幅度；不猜测根因，不更换环境或放宽，不再重放。
- [准入原始日志](evidence/p-hard-20261216a-pickle-resume/admit-transcript.txt) · [实际完整终态](evidence/p-hard-20261216a-pickle-resume/complete.json) · [systemd 外层实测](evidence/p-hard-20261216a-pickle-resume/service.json) · [原 FIFO 回执](evidence/p-hard-20261216a-pickle-resume/fifo/p_hard.result.json)。完整终态 SHA256 `6368fca75856e29b530384ffb5fbfdf5081c0b203dbcabf6402a58f9975327b2`，保留第一次 [工程停止及完全回执](P_HARD_FIRST_STOP.md)；不覆盖旧资产或修改 main。
- **这次内部资源**：CPU 14.932729 核秒／墙钟 15.043648 秒／主存峰 958,681,088 字节／新增盘 208,896 字节。**两次累计按独立 systemd 外层实测保守记账**：CPU 19.635 核秒、墙钟 20.537 秒、GPU 0、swap 0、总新增盘 454,656 字节、主存峰约 1.326 GiB。内部累计回执分别为 19.606729 核秒和 20.500648 秒。均未触及原硬限。
- 唯一恢复已耗尽。本案状态是“能读取旧对照缓存，但无法逐行复现同一旧对照”，而不是对普通匹配正类软目标或硬目标作效果判断。不恢复第二次、不排任何新试验。K、C-NEAR 各自原队列和夜训 hold 未被 P-hard 修改。
