# 本地复现与边界

归档只含代码及聚合读数。Mac Python 3.11.15，torch 2.13.0、OpenCV 5.0.0、NumPy 2.2.6、SciPy 1.15.3、Pillow 11.3.0，使用仓库自带 Ultralytics。无需下载。在研究 worktree 根目录执行，`MMD` 指向保有原始缓存的工作区，`ANN` 是既有 Train1400 COCO 文件。所有图像均按档案清单从本地官方训练 ZIP 的 visible 目录逐项读取。未解包数据集。

```bash
export MMD="$HOME/Documents/mmd"
export ANN=/private/tmp/mmd-astra1217/data/mmd-r11-coco/train.json
export PYTHONPATH="$PWD"
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY="$HOME/.conda/envs/py311/bin/python"
D=$(mktemp -d)
export YOLO_CONFIG_DIR="$D"
git show 3e8489a:docs/evidence/c3r-admission-20261214/A.txt > "$D/A.txt"
git show 3e8489a:docs/evidence/c3r-admission-20261214/B.txt > "$D/B.txt"
cd research/edge_motion
"$PY" -B probe.py "$MMD" "$ANN" "$D/A.txt" "$HOME/Downloads/Train2000.zip" > "$D/motion.json"
"$PY" -B foveate.py "$MMD" "$ANN" "$D/B.txt" "$HOME/Downloads/Train2000.zip" > "$D/density.json"
"$PY" -B localize.py "$MMD" "$ANN" "$D/A.txt" "$HOME/Downloads/Train2000.zip" > "$D/null.json"
"$PY" -B demonstrate.py "$MMD" "$ANN" "$D/A.txt" "$HOME/Downloads/Train2000.zip" > "$D/transport.json"
```

- 首次尝试按历史 MILP 重算 A 分出的 JSON 哈希为 `e717315b…`，不符冻结身份，读图前停止。改用 [3e8489a 的现成名单](https://github.com/luqie0106/multimodal-object-detection/tree/3e8489a/docs/evidence/c3r-admission-20261214)，A/B 分别复原为 `69f8802e…` / `3a5e334c…`，无需重解优化。实跑名单来自该提交的本地 worktree。场景表 `runs/val/mmd-r4a-scene-reviewed.json` 只索引训练侧，A 与 B 分组交集为零。完整名单及模型哈希见源码或读数。
- 已有 COCO 权重位于 `weights/pretrained/yolo11s.pt`。R0 为 `runs/rgbdt/mmd-r3-r0-rgb-1024-b4-150ep-seed0/weights/best.pt`，RGB 3 通道、12 类、Train1400 训练内代理。没有以该端点替代未来 A700 父模型。原生评测函数见 [E05](../../e05_competition_eval.py)。
- [位移](motion.json)、[采样](density.json)、[正交分解](null.json)分别用 86.60、180.61、32.21 墙秒，峰值 RSS 864、890、563 MiB，退出均为 0。另有 [6 图特征接口](transport.json) 退出 0，未单独计时。第一个诊断为了匹配用 GT，第二个的所有视图在读取该图评价框之前确定，第三个明确使用给定边附近的人工定位任务。三个样本集不作为互相独立的重复实验。
- CPU 已验证单调轴映射：1024×576 和 1024² 三个示例框正反变换最大误差 0，错位控制与原密度排序一致。生产前仍需核对原 PIL 路径、模型内格点、真正的推理回映和 GPU 数值。本目录没有调用调度器、做线上提交或修改已有入口。
