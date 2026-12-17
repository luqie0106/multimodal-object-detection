# VP12 | 跨图视觉类别原型检测器，申请一次独立资产筛查，未训练

**判断：值得给一次有上限的低成本验证，不值得直接押完整长训。** 与现有闭集 YOLO 一样是密集单阶段，区别是预训练对齐、监督和原生分类器生成方式，不是新骨干。用训练集跨图框直接生成类原型，能在目标图没有同类先验框时启动搜索；区别于 SIB-1 由目标图已有框触发同图示例、SAM 输出补框，区别于 Cascade 的候选再回归、ECDet 的查询与额外稠密损失。若通用预训练的空间响应识别不了小目标，末层读出也无力救回，因此不能把类别原型当成可靠的定位改进。

## 来源和局限

[YOLOE ICCV 2025 §4/Table 1、4、6](https://arxiv.org/pdf/2503.07465)：LVIS minival 独立消融，Mask pool 30.4 → SAVPE 31.9；11L 视觉提示固定 AP 33.7，低于文本 35.2。COCO 11L 只探测分类层 10 轮框 AP 45.1，80 轮全训 52.6，并没有超过常规 YOLO11-L 600 轮 53.3。以上不构成本域正收益证据，不是本文配方实测。原文每类抽 16 图；本次用 A700 全部有效同类图，额外允许三个定位末层适配，属于项目迁移而非复现。

[THU-MIG](https://github.com/THU-MIG/yoloe) 与[本地 Ultralytics 上游](https://github.com/ultralytics/ultralytics) AGPL‑3.0。MMD 本地树 641c2940c173b78bf0484627fb7e5ac123c4bf4f，8.4.21 已含 [SAVPE、取均值和归一化](https://docs.ultralytics.com/reference/models/yolo/yoloe/val/)，无需安装另一个框架或 CLIP。 [官方可提示分割权重](https://docs.ultralytics.com/models/yoloe/) 唯一允许来源 [v8.3.0 yoloe-11l-seg.pt](https://github.com/ultralytics/assets/releases/download/v8.3.0/yoloe-11l-seg.pt)，70,982,416 字节，非 pf。厂商发布元数据 digest 为空，未下载、未验实物；批准后从官方获取并在部署时核对 SHA256。使用通用公开预训练，不引入外部训练数据。遵守 AGPL，若分发模型或软件需另外核对义务。

## 单臂方案

* 复用 R20/C3‑R 的 A/B 清单 SHA 和场景隔离；A700 5,093 框为唯一支持和训练数据。B700 5,296 框仅在 CPU 统一评价；不读取 H600 或 Test1000。按 E05 类别顺序，1024 正方形等比 letterbox。原生 stride-8 同图同类框取并集，空掩码不参与原型，按有效图等权均值后 L2 归一化。将 12×512 原型折进检测头，去掉分割头。
* V0 冻结可视原型基准；V1 唯一主臂，冻结骨干、颈部和 BN，仅开放三尺度类别及 DFL 末端投影 21,732 参数。原生 task-aligned、box/cls/DFL loss，FP32、batch2、AdamW 3e-4、wd 1e-4，seed 20261217，10 轮固定 Final，3,500 更新。固定原图无增强，不选 Best、不改提示、不调权重。V1−V0 仅解释为适配增量，不证明视觉提示比文本好。保留原型、分类和定位层及候选。
* B700 单模与真实固定三族 W0（43.30130565%）分开报告。原生置信度 .001、同类 NMS .70、最多300候选，WBF .75，E05 每图最多100。主量 V1 作为独立一条 ×2 流加入原 2:4:4 池的实际 mAP50–95 增量，同时报告原 F ×2 槽等权替换、V0 和十档/逐类 AP。加流改变 WBF 来源数，不能单凭加流证明信息独立；替换也正时才有简化原组合的直接证据。不重训旧亲本，不把 B700 当独立确认。主量正则另报成熟池确认，不自动生产；若无加流实益而替换亦不正，终止此路线；仅替换正则只建议复核替换。
* 预算请求（未释放）：GPU 持锁 25 分钟，CPU 50 核分钟，墙钟 45 分钟，内存 7 GiB，reserved 上限 5 GiB，新增 1 GiB。共 700 张支持图、7,000 次曝光、1,400 张评价，合计约 9,100 图，25 分钟相当于含开销至少 6.07 图/秒，非 RTX5050 实测。训练前 32 步计费，根据 V0 实耗、训练吞吐与剩余导出外推，若超限则停止，不删对照。预算与 GPU 互斥由已有 FIFO/systemd 执行。成熟迁移另批，若走生产只需缓存 12 原型和末层，一次全图前向，无在线示例或文本模型。

## 可执行交接

Mac 合成 CPU：未下载真实权重，未更新模型。随机同构 11L-seg→检测 1,108 项全部加载，仅 62 项分割独有；折叠、两头梯度、假样本逆变换、NMS、E05 一致性与末层再加载通过，详见 synthetic.json。真实权重与 CUDA 入口、R20 CPU 评分仍未实跑。仅授权后从 TX 项目根目录按现有队列执行，先核对官方来源 SHA 并保留回执；不要让首次联网下载与训练混在一起。

```sh
export PYTHONPATH=$PWD YOLO_AUTOINSTALL=false YOLO_OFFLINE=true OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
# $job 为新独立目录，$sha 为部署前核过的官方文件 SHA256，$src 为本目录
~/miniconda3/envs/fusion/bin/python -Bu "$src/adapt.py" --weight "$checkpoint" --sha256 "$sha" --out "$job" --max-s 1500 --max-gib 5
# 释放 GPU 后
CUDA_VISIBLE_DEVICES='' runs/ops/r45-production-20261207/prodenv/bin/python -Bu "$src/score.py" "$job"
```
