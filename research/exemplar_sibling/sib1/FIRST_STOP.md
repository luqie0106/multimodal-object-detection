# SIB-1 首次执行｜GPU 完整封存，评分尚未开始

**工程停，不是科研 STOP。** [冻结协议 65a7c73](../SIB1_FREEZE.md)下，北京时间 2026-12-16 20:01 左右，在 E-SIDE 回执恢复、DA-0、Z-ROI 续作都完成之后，原 FIFO 领取 [源 d5925cd](https://github.com/luqie0106/multimodal-object-detection/tree/d5925cd597b7e8707e3a3e33e316927060236a0a/research/exemplar_sibling/sib1)。Dense/RF Full 的 hold 未改变。

- 首 32 张有请求的图、57 个请求全部计入；之前八张的实际几何接口观察到 N 输入 0 个示例，E 输入 1 个正示例。官方检查点无缺失检测参数，额外未载的 SAM2 tracker 卷积符合只走 PCS 的合同。
- 全量返回 **700 图**（682 张实际编码）、**1,366 N + 1,366 E**；先封存 native SHA-256 `2cb3149cd0af873b48c814e419633d65361d5a970785a17ca213c38c62bf40c4`。累计 CPU **338.524 核秒**、GPU 锁 **355.309 秒**、FIFO 墙钟 **363.681 秒**、RAM 峰值 **9,461,796,864 B**，禁 swap，均在冻结硬限。
- CPU 在校验 sealed metadata 时失败：GPU 写入的是 `request_sha`，评分桥却索取 `requests_sha`。此断点在任何 B700 标签打开之前。未生成正式 AP、严格新增计数、重复及背景归因。原 GPU 资产和退出号均保留；父 FIFO 自身的协调退出 0 不代表子评分成功。
- 仅准备了一个工程修复：把评分入口读键改成原封存键，严格复用原 N/E 与所有评分门，只续跑 CPU，零新 GPU，不更改源请求、原框或协议。**恢复待单独确认，未部署、未入队。**

[首32/权重与实际接口](evidence/first-attempt/admission.json) · [完整封存](evidence/first-attempt/seal.json) · [GPU 回执](evidence/first-attempt/infer-transcript.txt) · [评分异常](evidence/first-attempt/score-transcript.txt) · [真实子服务](evidence/first-attempt/service.json) · [原 FIFO](evidence/first-attempt/fifo/sib1.result.json) · [待批 CPU 恢复](recovery/resume.py)。未读 H600/Test1000，未训练、提交或修改生产。
