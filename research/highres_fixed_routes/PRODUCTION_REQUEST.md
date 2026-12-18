# 1280 单次 P0 生产资源申请（未执行）

目标：只替换 61.7 RealHS 的 XFinal 原生 ×4 流；不新增融合票，不执行 ×2 方案，不自动提交。线上效果未知。真实生产 R34 清单 XFinal 基础流 index18，原 checkpoint 592ccd9ca0…，档案候选 SHA 4d3cb4ff66…。H600 母体和生产的其他来源不同，只有该单槽政策一致，不可假定效应迁移。启动前须精确校验原 Test1000 已有锚点 S0/ZIP/TXT、父槽顺序/权重/身份，接口不一致即停，不改到 C3、C4、Best、IRX 或其他槽。

权重选择 a55e9624558587c19d089e9b077049751460e8c108cc44fe88c70a951eef04ac（1280-clock，7569 步，完整 2700 s）。归档只有 H600 合法候选，检查范围内无此权重正式 Test1000 预测。旧 XFinal 生产候选并非该权重，不能代替新流；其余源/原锚点/模型级 SAM 身份一致缓存可复用。生产固定选择与验证同模型路径：`ecdet-highres-fullimage-prep-20261217a/pair-v2-border-r1/paired.py` 的 1280 config、eval transform/decoder 严格加载；整图 RGB square1280、batch1、单视图，不增 TTA；BF16 前向、FP32 规范候选坐标和分数，固定 Top300、>=.001、class NMS70 和原图尺寸逆变换。现有 `export_final_h600.py` 插有标签读取与评分，不能直接改路径执行；应移植其相同图像/算子/解码路径到只读取身份与原图尺寸、无真值的生产接口。真实 Test1000 原生入口尚未运行验证。

预计 1,000 图原生约 96.6 秒，以 600 图已测 57.94 秒估算，非实测 Test1000；建议 subcap 4 GPU 分钟。SAM 相关实测：VP12 V0/V1 约216/205秒（约1.2/1.4万变更提示），IR-Bag T 约273秒（约4.6万剩余变更提示），RF 同槽整段 GPU 占用约275秒。全 100,000 提示变化不应根据这些点值作保证；规划 subcap 10 GPU 分钟、首32图实测有安全余量才接续。两阶段累计 GPU 硬限15分钟，CPU 50核分钟，壁钟35分钟，RAM 10 GiB，CUDA reserved 原生6.8 GiB/SAM 4.8 GiB，新增磁盘2 GiB，禁swap。相近任务墙/CPU约14–16分钟，资源硬限不是耗时承诺。

完整独立重走 WBF、原冻结 RealCredit/TransferExpanded、NMS90、Top100、SAM33、Agree20、HS，S0 后只复用 SHA 与像素提示完全相同的 SAM 证据，变化须重算。保留原61.7，验包 CRC、千图、12类、每图≤100、SHA，再拉回 Mac 人工提交，不出第二个包。

仅完成元数据核算。没读取 Test1000 图像或预测内容、没跑导出/生产，也未改实际队列。
