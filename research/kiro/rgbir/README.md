# R12-IRX：ECDet-X RGB+IR 早融合（准备，未授权 GPU）

冻结设计、门槛与预算见 [protocol.json](protocol.json)，依据见第十二轮报告第 6 节。

## 改动范围

只改三处，其余全部沿用 ECDet Final50 的正式入口（RB `research/ecdet_x/train_formal.py`、`formal_loop.py`、`ecdet_x_tx_1024_mmd*.yml`）。

1. **模型**：`ir_stem.install(model)`。在加载预训练检测器之后、建 EMA 和 optimizer 之前调用。它把 `backbone.backbone.patch_embed.convs[0]` 换成 `IRStem`，新增一个零初始化的 3→C0 卷积，输出为 `act(BN(conv_rgb(RGB) + ir_conv(IR)))`。初始时与 RGB 模型逐位相同。deploy 融合对它是空操作。
2. **optimizer**：在两个 backbone 组的正则里加 `(?!.*ir_conv)`，再加一组：

   ```yaml
   - params: '^(?=.*ir_conv).*$'
     lr: 0.00005
   ```

3. **数据**：同名 `infrared/` 文件作为第 4–6 通道。所有几何操作（Mosaic 布局及其另外三块、ZoomOut、IoUCrop、Sanitize、HFlip、Resize）对 RGB 与 IR 用同一组参数，光度增强只作用于 RGB。两种模态各自做 ImageNet 归一化后拼成 6 通道。优先移植 route2 在 DEIMv2 上已跑通两次的 6 通道 dataset 与 Mosaic 重写（队友 AutoDL 副本）。如果移植超过一个工作日，停下并报告。

导出 H600 时另做两个推理对照：IR 置零（黑图，`ir_stem.black_ir_`）、IR 置换（按 H600 stem 排序取前一张图的 IR，与 route2 相同）。

## 执行顺序（获批后）

1. G0：在真实入口上检查初始等价、一次真实更新、optimizer 分组和 EMA，并目视检查两张 Mosaic 样本的 IR 布局。
2. Train1400 50 轮（35,000 次更新，5050 BF16，约 4.1 h），只用 Final EMA。
3. H600 导出三份（真实 IR、置零、置换），统一评分；P2E2、P13E2 在 S0 层把 ECDet2 流（权重 2）换成 IRX，其余固定。
4. 按 G1–G3 判定。任一不过则结案，不做变体。
5. 通过后做 Train2000 Full50（约 5.8 h），再按 protocol 的 `on_pass.production` 生成最多两个包。

## CPU 检查

```bash
PYTHONPATH=<torch 目录>:research/kiro/rgbir python3 research/kiro/rgbir/test_ir_stem.py
```

只验证 `IRStem` 的一个关键性质：初始时与 RGB 等价、IR 权重能拿到梯度、optimizer 分组互斥、deploy 无副作用。替身层按 EdgeCrafter @d8752b75 的 `ConvNormLayer_fuse` 写成。真实模型上的检查是 G0。
