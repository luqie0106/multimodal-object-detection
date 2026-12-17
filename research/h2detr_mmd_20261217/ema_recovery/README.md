# H2-DETR EMA dtype 恢复与排队

**原工程故障，不是显存不够或科研阴性。** #98 的 VisDrone M 1024² b2 已执行首批优化器调用，随后 EMA 将非浮点 `decoder.reg_scale`（原生 Long 常量）和浮点参数放进同一 foreach lerp，RTX 实报 `"lerp_cuda" not implemented for 'Long'`。没有成功登记完整训练步或可续 EMA，X/L 当时权重不齐。旧完整回执 SHA256 `1a8aa64dca99474ec7885b4d089d0d82e5784c3c60c826884cddd8bfeaf00ceb`，旧 admission SHA `4a0c43db7464bb35e9be2a7c14caffd8222f468b913d140da023b9080019acb0` 保留，不覆盖。
  
只把 foreach EMA 限定到浮点参数；整数/布尔离散值原样 copy，不改学习率、EMA 融合系数、模型、数据、训练剂量和原1024²。正式上游 EMA 只插值浮点 `engine/optim/ema.py`；这里保持一致的浮点更新数学，离散值复制；这个模型唯一离散参数本来就是不训练的常量，冻结 BN 的统计和计数也保持原样。

用真实 VisDrone M 官方权重和 Train1400 图2/6、b2 1024 跑完完整 matcher / DN / FDR / AdamW 后 EMA。主干可训练参数正常更新，loss59.639286、裁剪前 norm520.309753；实证浮点与同系数原公式一致，Long/Bool复制正确，冻结 BN 状态位级一致。CPU26.77核秒／墙27.95秒／RSS约4.87GiB，GPU0。GPU 恢复以实际输出为准，不把CPU通过当作GPU完成。

**同120分钟限额：**旧 GPU7.037765s、CPU5.897073核秒、墙7.038074秒计入原上限；恢复GPU上限7192.962235秒，沿用夜间实际GPU钟与最终EMA留量，不早停到保守预测步数。从原官方亲本重启，不回读空或不完整端点、不训练重试。独立目录不覆盖旧文件。登记时 #101 NRF 已在运行，原锁内插入 #102 H2 EMA 恢复，原 MTPD 等等待项整体接续，旧 H2 #98 仍 skipped，没抢占、没重启，我未启动GPU。规格 SHA `fe03ce8a3daff09e98f961d81d2d569c38fc6a0b596558dc71e66c64693b4c24`，清单 `fc01b0be7618341fc31b1e95b73a107b0b90f6fd706e09943572bd0246819ca5`，入队前全校验。
