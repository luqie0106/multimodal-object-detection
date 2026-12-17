# H2-DETR M：固定 H600 原生及双池换槽

正式评价授权 `Sentinel_3831bc3d4f2081918d3d96b678c44a28`。实际持久队列 #108，登记时 #107 高分辨率恢复在运行，原下一项 Reg-IR8 及其他相对顺序不动。只读评估：未训练、未看 Test1000、无生产转换。入队时未实际执行 GPU、尚无 AP。

- TX 收据确认 VisDrone M 迁移 Train1400，1024²、b2、23842 更新、47684 样本曝光／34.06轮。终点 EMA SHA256 `31717e75c492b2e9549b5b6e9ee22116fe46815bf5cde8dd7aa1673827b9ea8f`，训练亲本官方 SHA `a2a07513eed245bfccec1f78270666a8bc8e37a8c3ac2ccabde88490e1ba433b`，前序权重和资产均保留。实际训练加首次失败 GPU 7136.281s，独立于本次5分钟评估预算。
- 复用 [6ce4c0d 训练端点原生部署](https://github.com/luqie0106/multimodal-object-detection/blob/6ce4c0dcfbc67209dbc04cc73aa51a1e3e87e6e9/research/h2detr_production/native.py) 的原生代码（只取载入和转换，不包含其生产导出入口）。FP32、固定1024²、12类，id＋水平镜像两视图同一个槽、类内NMS70，不增加票。正式原生单模只看 id 的Top100；成熟池仅换真实 C3 直接票 ×4，不碰 XFinal、ECDet/IRX ×2、R6/R7、C4/Best 旁路，保持38.5/42.5，WBF75/真实折外 RealCredit/TransferExpanded、NMS90、Top100。先逐图完全复现封存 REF，再统计固定 mAP 及十档、逐类、场景配对区间和严格匹配得失。成熟双池共享 H600，且均无SAM/Agree20/HS；不当作线上。训练/评价文件图像 stem 0交叠，另报告训练场景不交叠子集，不把 H600 当全新独立盲测。
- CPU 实测：真权重全模型＋Train1400图2两视图得到280/271合格候选，未初始化CUDA。第一次常量图全裁剪掉，保留失败，实图才验证正式入口。原 P2E2/P13E2 各一张真实历史图两池各100行完全相同，读取1400+600份纯图像元数据核验 disjoint，未读取评价真值做分数。累计预检53.21 CPU核秒，54.16墙钟秒，最高RSS2.096 GiB。
- 正式 GPU 300s／CPU1500核秒／墙2100s（预检消耗扣除）／主存7 GiB／CUDA reserved5 GiB／新增盘0.5 GiB／无swap。首32图在原预算内外推，不会因为H2局部结果加臂。独立系统服务持有原锁直到导出退出且候选持久可核验，再释放进入原CPU评分；原FIFO仍等待任务CPU尾段退出，未改调度器或声称已消除尾段排队。
- TX 冻结规格 SHA256 `5168b8d561ea93ebb454fbe809091082fdeea50e9d7241c24af020382d2021dc`；运行清单 `6921d35a4a6846f21529a0613f5dc373219f82697017c5a403f7166cc1fd80be`。