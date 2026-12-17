# ECDet 1024/1280 配对实验：1280 第 156 批非有限值取证（2026-12-17）

**ENGINEERING_STOP，非科研阴性。** 仅诊断。未修训练脚本、未发起 GPU、未关闭 DN、未访问 H600/Test1000 样本，未改队列或覆盖原始失败现场。

## 实际终点

- 1024：32 次成功更新，最后 image_id 1141。1280：155 次成功更新，最后 image_id 1086，loss 22.8104782、裁剪前范数 254.05833。两臂前 32 次均完成，随后按原顺序先继续 1280。第 156 批（epoch=0、step=155，batch=1）在 criterion 内中止，未反向、未更新参数、未更新 EMA。尚未到共同 5727 步保存点，无可用于配对验证的训练端点。
- 亲本为 Dense1400 final EMA，last_epoch=49、updates=35000；原入口核对训练身份及权重 SHA256，去除 dense_aux.*，仅重建 decoder.anchors 和 decoder.valid_mask，原生状态严格载入，无随机替换检测头。BN 固定，前向 BF16 autocast，criterion 禁用 autocast 并递归升 FP32。不是权重加载阶段出错。
- 正式任务 result/complete.json：exit 1，GPU 占锁 75.415846 秒、CPU 96.636358 核秒、墙钟 75.417866 秒、RAM 峰值 4721684480 B，新增 28069 B。1280 最后成功步 reserved 峰值 4471128064 B。诊断另行进行两次低优先级单线程 CPU 数据路径重放（一次模拟 worker 种子、一次原 DataLoader），GPU 0；诊断未单独采集精确核秒，不能与正式任务混记。
- 原故障回执只记录 loss_mal_dn_{0,1,2,3,pre} 非有限，未封存当时的中间张量。下述图像身份由顺序和重放定位，非从原失败批直接读取。

## 可复现原因

1. Train1400 标注 SHA 验证，seed=46、epoch=0、随机排列、单 worker，顺序与两份轨迹 32/32、155/155 完全吻合。第 156 批为 dataset index 72、image_id 109、000003_023_00000089.png（1920×1080），原图 7 GT。实际 DataLoader 重放前 155 批均非空，第 156 批图像张量有限，标签为空。
2. RandomIoUCrop 产生 624×885 画布，第一次清理后唯一有效框 xyxy 为 [0,0,624,448.9993896484375]。翻转后 FP32 Resize 输出 [−0,0,1280.0001220703125,649.4002685546875]。x2 高于合法上界 1280 整整一个 FP32 ULP，第二次 SanitizeBoundingBoxes 删除整个框。故障不是原图没有 GT，也不支持“1280 显存不够”的解释。
3. 原 denoising.py 对此 batch 生成 dn_num_group=0、dn_num_split=[0,300]。原 criterion.py 已将 dn_num_boxes=0 的分母保护为 1，但 MAL 的 unreduced BCE 形状为 [1,0,12]（FP32）。第 159 行 mean(1) 首次产生 [1,12] 的 12 个 NaN，之后乘 0 仍为 NaN。CPU 调用原 loss_labels_mal（空张量，不需要权重或模型前向）精确复现。四层及 pre 共享空 DN 轴，解释了为何同时受影响。无需假定 BF16 溢出、梯度爆炸或亲本初始化错误。完整 GPU 中间值未保存，不宣称已逐张量复核 GPU 现场。

## 建议，未实施

若获准，仅在两臂共同的 Resize 与第二次清理之间，对原本合法且贴边、缩放后仅越界 1 ULP 的坐标恢复到精确画布边界，不放宽一般非法框、不变更 DN、损失或采样次序。以同一原框及真正越界反例做 CPU 回归，保留空标签和非有限保护；另有真正空 GT 时不能用此原因解释。没有第 155 步可续的完整检查点；任何再训练须明确授权和累计计费。未进行额外训练或评价。

## 原件 SHA256

相对路径：runs/research/ecdet-highres-fullimage-20261217a/result；源码为 ecdet-highres-fullimage-prep-20261217a/pair-v1 和 ecdet_x_migration_20261209/source-guarded-04/ecdetseg/engine/edgecrafter。

```
3bf95f4ecb9bbb246d15d86327c722045d16b6c7e49a269c677162f46303669c  Dense1400 final (frozen plan)
c5447da8e96a149a91bf7fd6007258b99fa7ba01e26193ce26f785dd50b1c694  Train1400 train.json
9f3c469abb2ec1c55514002e27ce15b6a87a785d9805c765058a5e63b7b88a77  paired.py
fb3b9607dfc874512d0c6cd396492838ae10bffc17513b876cbabb6a8501855e  contract.py
561e20b547f88937a875cd4553e517b20fbd558a826b7c0bf0edaa42af0d3e26  criterion.py
357a1f765034a7ef4a5d40f08ade546591e11bc53ef8c0e2f45849e877bd7c9f  denoising.py
cb4177184d12d7543f186b2c9ac4a61b8077adf92255163b13a4aa0094a5aaae  1024-updates.jsonl
ccc9486e1c68def835565a8497a241165c0176d28db95072a2eaee3f27174087  1280-updates.jsonl
c273861f9b462282525ba8cd345d55386bea13d0b24ece9dbeda2faf068fdefa  complete.json
386453b487443ffbd7e247d21be4f2b82246fd5082553e34a468dee16a521632  frozen_plan.json
ad7623d27af27226eccbd87c96607064666810ff2ecad6f63082f6177b967585  gpu_error.json
```

## 取证命令（已执行、仅限授权诊断）

从项目根目录执行；shell 变量 P 指向上述 pair-v1。没有调用训练函数，末段只构造空的 DN 张量，并使用原函数与行级观测。

```bash
cd "$P"; CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 ionice -c3 nice -n19 timeout 55 "$HOME"/projects/mmd/.r45-envs/ltdetr/bin/python -Bu - <<'PY'
from paired import *
sys.path[:0]=[str(DENSE),str(SRC)]
import torch
torch.set_num_threads(1)
cfg=setup_config(CONFIG,1280,'cpu',Path('/tmp'))
dl=cfg.train_dataloader
def logbox(op):
 def wrapper(*a,**k):
  res=op(*a,**k)
  if res[1]['image_id'].item()==109:print(type(op).__name__,res[1]['boxes'].tolist(),res[1]['boxes'].dtype)
  return res
 return wrapper
dl.dataset._transforms.transforms=[logbox(t) for t in dl.dataset._transforms.transforms]
it=iter(batches(torch,dl,0))
for i in range(156):
 x,t=next(it)
 if i<155:assert len(t[0]['labels'])
print(i,t[0]['image_id'],x.shape,torch.isfinite(x).all(),len(t[0]['labels']))
del it
crit=cfg.criterion
from engine.edgecrafter.denoising import get_contrastive_denoising_training_group as DN
from engine.edgecrafter.criterion import _mmd_criterion_outputs_fp32 as up
import torch.nn.functional as F
a,b,m,dn=DN(t,12,300,torch.nn.Embedding(13,256),num_denoising=100)
print(dn)
idx=crit.get_cdn_matched_indices(dn,t)
z=up(dict(pred_boxes=torch.zeros(1,a.shape[1],4,dtype=torch.bfloat16),pred_logits=torch.zeros(1,a.shape[1],12,dtype=torch.bfloat16)))
def trace(frame,event,arg):
 if event=='line' and frame.f_code.co_name=='loss_labels_mal' and frame.f_lineno==159:
  l=frame.f_locals['loss'];print('BCE',l.shape,l.dtype,'mean',l.mean(1),'MAL straight sum',l.sum())
 return trace
sys.settrace(trace)
print(crit.loss_labels_mal(z,t,idx,1))
sys.settrace(None)
print('cuda',torch.cuda.is_initialized())
PY
```
