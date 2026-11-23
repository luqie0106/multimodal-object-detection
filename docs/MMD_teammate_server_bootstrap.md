# AutoDL 服务器从零到 E1（Route 2 运行手册）

配套 `MMD_teammate_experiment_roadmap.md`、`MMD_teammate_experiment_ledger.md`。目标：一台刚租的 AutoDL 实例，30 分钟内具备跑 E1 基线（1400 张、1024、batch 4、60ep）的条件。

## 0. 选型与准备（下单前）

| 项 | 建议 |
|---|---|
| 卡 | RTX 4090 24G（¥1.98/h）或 3090 24G（¥1.39/h） |
| 镜像 | PyTorch 2.x + Python 3.10（自带 CUDA 12.x） |
| 磁盘 | 系统盘 30G **不够**；加数据盘 50G（挂在 `/root/autodl-tmp`） |
| 计费 | 按量，用完关机/释放 |

数据量：`Train2000` 12.18 GB / 8001 文件，`Test1000` 5.60 GB / 3000 文件，合计约 18 GB。上传用站内「数据集/网盘导入」，**不要**用 GPU 模式边传边等。

## 1. 上机

```bash
ssh -p <端口> root@<实例地址>
nvidia-smi                     # 确认卡和显存
df -h /root/autodl-tmp         # 确认数据盘
```

## 2. 取代码

```bash
cd /root/autodl-tmp
git clone -b route2-teammate https://github.com/luqie0106/multimodal-object-detection.git mmd
cd mmd
git rev-parse HEAD             # 记进台账
```

## 3. 放数据与权重

目录结构与仓库约定一致，`datasets/` 放在数据盘、仓库里做软链：

```bash
mkdir -p /root/autodl-tmp/datasets
ln -s /root/autodl-tmp/datasets /root/autodl-tmp/mmd/datasets

# 期望结构
# datasets/Train2000/{visible,infrared,depth,labels}
# datasets/Test1000/visible

# 计数校验（应分别为 2000 2000 2000 2000 1000）
for m in visible infrared depth labels; do printf '%s ' "$m"; ls -1 /root/autodl-tmp/mmd/datasets/Train2000/$m | wc -l; done
ls -1 /root/autodl-tmp/mmd/datasets/Test1000/visible | wc -l
du -sh /root/autodl-tmp/mmd/datasets   # 约 18G

# 预训练权重
mkdir -p weights/pretrained
wget -O weights/pretrained/yolo11s.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt
sha256sum weights/pretrained/yolo11s.pt
# 必须等于 85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5
```

## 4. 审计（E0 准入）

```bash
bash -n tools/teammate/*.sh
mkdir -p runs/_transfer
bash tools/teammate/audit_server.sh | tee runs/_transfer/audit.log
```

必须全部满足才进入训练：

- `kind: linux`（不是 gitbash/macos）
- GPU 型号与显存正确、`nvidia-smi` 里**没有别人的计算进程**
- `torch ... available True`
- 上面四类图片计数与 Test1000 计数正确
- `yolo11s.pt` 的 SHA-256 匹配
- `.e02-split` 三个哈希与 `train_bt.py:17` 完全一致（不是只看前后缀）

## 5. 环境

```bash
bash tools/teammate/setup_env.sh
```

脚本做三件事：`pip install -e . --no-deps`、装 `ensemble-boxes==1.0.11`、校验导入与数据/权重/划分。

## 6. E1 基线（唯一变量：无）

```bash
EPOCHS=60 IMGSZ=1024 BATCH=4 tools/teammate/run_train.sh start rgb e1-rgb-baseline
```

启动后会打印 `pid`、`stdout`、`stderr`、`launcher`、`meta` 五个路径。SSH 断开不影响。

监控：

```bash
tail -f runs/rgbdt/e1-rgb-baseline/stdout.log     # 看 BT epoch=... peak_allocated=...
cat runs/rgbdt/e1-rgb-baseline/run_meta.json      # git commit / seed / 权重 SHA
cat runs/rgbdt/e1-rgb-baseline/exit_code.txt      # 结束后才有
```

判定：退出码 0、60 行 `results.csv`、无 OOM、无 CPU fallback、无非有限损失。
中途断线用 `tools/teammate/run_train.sh resume e1-rgb-baseline` 续跑。

## 7. E1 评分（比赛口径，600 张留出）

```bash
python make_results_zip.py \
  --model runs/rgbdt/e1-rgb-baseline/weights/best.pt:1024 \
  --val-list .e02-split/multimodal_val_30.txt --dataset datasets/Train2000 \
  --baseline-results runs/val/bt1-followups/tta \
  --output runs/val/route2/e1-1024 --device 0
```

`--baseline-results` 会先复算基线并核对 `score.json`，不一致会直接报错（这是一道防错闸），并输出 `comparison.json` 的逐类差值与 delta。

## 8. E2/E3 弱类重采样

```bash
python dataset_tools/make_rfs_list.py --dataset datasets/Train2000 \
  --train-list .e02-split/multimodal_train_70.txt --threshold 0.10 --output .e02-split/rfs010.txt
python dataset_tools/make_rfs_list.py --dataset datasets/Train2000 \
  --train-list .e02-split/multimodal_train_70.txt --threshold 0.25 --output .e02-split/rfs025.txt
```

离线合成数据已验过该脚本（阈值 0.10/0.15/0.40 的重复直方图与实现一致），真实 1400 张上的期望：

| 阈值 | 期望重复 | 期望行数 |
|---|---|---:|
| 0.10 | ball×2、boat×2、tricycle×3，sign/bicycle×1 | 约 1527 |
| 0.25 | ball×3、boat×3、tricycle×5、bicycle×2，sign×1 | 约 1804 |

跑出来行数与上表明显不符（比如差几十行）时先查类别计数再训练。

训练时只加一个参数：

```bash
EPOCHS=60 IMGSZ=1024 BATCH=4 tools/teammate/run_train.sh start rgb e2-rfs010 --train-list .e02-split/rfs010.txt
```

> `.e02-split/rfs*.txt` 属于生成物，不要提交进 Git。

## 9. 结果回传与关机

```bash
tar -czf /root/autodl-tmp/route2-e1.tgz \
  runs/rgbdt/e1-rgb-baseline/{results.csv,args.yaml,provenance.json,run_meta.json,stdout.log,exit_code.txt} \
  runs/rgbdt/e1-rgb-baseline/weights/best.pt \
  runs/val/route2/e1-1024/{score.json,comparison.json,results.zip} \
  runs/_transfer/audit.log
```

本地 `scp -P <端口> root@<地址>:/root/autodl-tmp/route2-e1.tgz .` 取回后：

1. 填台账 §3 结果表；
2. 关掉实例，不用就释放；
3. `datasets/Test1000` 属赛题保密数据，释放前确认已随实例删除，不要留在公开网盘。

## 10. 硬约束（每次照做）

- **禁止给 `.e02-split` 加 `eol=lf` 或 `text=auto`。** 仓库里这三份文件以 CRLF 存储，`train_bt.py` 的 `SPLIT_HASHES` 按 CRLF 计算；改变换行会让 `verify_split()` 直接失败。
- 训练集固定 1400（`.e02-split/multimodal_train_70.txt`），本轮不用 `--full`。
- 不读写天选（Route 1）的任何产物；不修改历史最佳结果。
- 训练只用官方数据，不做外部数据扩充；不使用测试集标签。
- 每次训练必须留下：独立目录、stdout/stderr、退出码、权重 SHA-256、git commit、随机种子。
