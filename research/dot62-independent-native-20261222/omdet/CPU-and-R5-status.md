# OmDet-Turbo 执行回执 · 2026-12-22

正式官方 checkpoint：`omlab/omdet-turbo-swin-tiny-hf`，revision `0baefcd002897ce30b1f5e840591fe0e7b99d3fb`，461,822,656 B，SHA-256 `439d1575d7e237ad565ed6969ea2a2dfcedf2086155e9ca3ac96cd6180a48cfd`。六个小件配置及词表亦检查摘要。天选 Fusion 原生 PyTorch 2.7.1+cu128 / TorchVision 0.22.1 / Transformers 4.55.4，正式加载无 missing / unexpected / mismatched learned keys。关掉自编译 CUDA kernel，真实调用官方模型与官方后处理；原生 640 输入，900 encoder/decoder 查询，12 个冻结一对一语义标签，官方 .30 / .50，不扫参。

## 真实 CPU 验证

32 张、32 个固定 B700 场景，明确为 Train1400 子集，和 H600 无重叠。源候选先封存，然后才读取真框和旧 F/R/D 原生流。214 个保留有类原生框，单图中位 2.399 秒，进程峰 RSS 1.261 GiB；新进程重新严载官方权重，首图 17 行完整输出逐值一致。冻结的 900 预解码框只用于旁证，不算有效检出。

| IoU | 旧池任意类几何不足 | OmDet 新正确类原生框 | 对应独立场景数 |
|---|---:|---:|---:|
| .50 | 19 | 0 | 0 |
| .75 | 92 | 2 | 1 |
| .85 | 165 | 3 | 3 |
| .90 | 227 | 2 | 2 |
| .95 | 273 | 2 | 2 |

这里的旧池是 B700 上已有 A-fit F/R/D 流，不是 H600 成熟 A。321 个 GT 中，共同缺框的19个目标均未被正确类别补回；预解码 .50 覆盖其中10个但不能当 TP。高 IoU 差异来自旧框定位不足，.95 含人和动物各一，不是单类样本；没有发现可确认的纯错类纠正收益。支持继续少量的固定定位互补验证，不主张新增召回，不替代 mAP。

冻结 H600 成熟 A 真实评分 ABI 在 CPU 上已检查两池各 4 张缓存逐行一致，保留旧 27 流；独立 OmDet 权重固定为 ×2。此步骤没读 H600 标签，也没编造 H600 候选。正式 E05 才读 H600 真框 / 145 新景组，报告总体、逐类/IoU、严格原生差异及新增/损失等。

## 正式运行

按用户本轮授权，真正 R5 **#341**（`dot62-omdet-native-20261222a-h600`）在 Detic #340 之后原子登记。正式登记回执当时为 queued；这一行不宣称 GPU 已经跑完。天选内置 NVMe 独立目录，固定零训练 H600 原生 id 视图。首8图实测内存及吞吐；不足30分钟短筛窗口的估算依据而非时间硬限；正式 E05 在候选封存与 GPU 真释放后由独立低优 CPU 服务自动接续。没有 Test1000、出包或修改 #250。

从天选 `~/projects/mmd` 运行下述**本地**评分入口，实际队列已建立时无需重复启动：
```sh
B="$HOME/.local/share/mmd-q-ssd-20261221/omdet-native-20261222a"
CUDA_VISIBLE_DEVICES='' taskset -c 6 nice -n 19 ionice -c 3   "$HOME/miniconda3/envs/fusion/bin/python" -Bu "$B/source/omdet_score_frozen.py" wait
```
