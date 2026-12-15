# 运行入口及证据边界

实验使用天选已验收的 R18 Linux 环境和同一组 H600 成员，非仅靠干净 clone 可运行。根目录为 ~/projects/mmd。依赖及 SHA 见仓库 docs/evidence/round18-e0-20261214/inputs.json 和本次 loader/inputs.json。依赖 runs/research/round18-e0-20261214b/{e0.py,protocol.md,P2E2.json,P13E2.json}；e0.py 与仓库 research/e0_round18/e0.py 一致。原 manifest/候选只读；e0.setup 保留既有小型导出身份自检，目录重定向避免覆盖；不重跑 R18 的任何实验臂。原生补框不算 WBF 成员，原池预测用 SHA 与逐行类别、分数、坐标验证，直接引用原比赛评分器的 REF 读数。所有其他臂使用 e0.scores → E.metrics → score_competition。

实际部署目录：~/projects/mmd/runs/research/geo-expert-oracle-20261215b。续查从现有结果读取，不重跑。复核用新目录，先复制本目录 diagnose.py 和 protocol.md，再按下方示例（在天选上）运行：

```bash
cd ~/projects/mmd
D=$PWD/runs/research/geo-expert-oracle-20261215b
U=mmd-geo-expert-oracle-20261215b
systemd-run --user --unit="$U" -p Nice=19 -p IOSchedulingClass=idle -p CPUWeight=1 -p CPUQuota=100% -p MemoryHigh=3G -p MemoryMax=4G -p MemorySwapMax=0 -p LimitCPU=1200 -p RuntimeMaxSec=1200 -p WorkingDirectory="$PWD" -p StandardOutput=append:"$D/run.log" -p StandardError=append:"$D/run.log" -p RemainAfterExit=yes --setenv=CUDA_VISIBLE_DEVICES= --setenv=PYTHONDONTWRITEBYTECODE=1 --setenv=OMP_NUM_THREADS=1 --setenv=OPENBLAS_NUM_THREADS=1 --setenv=MKL_NUM_THREADS=1 --setenv=NUMEXPR_NUM_THREADS=1 --setenv=NUMBA_NUM_THREADS=1 "$PWD/runs/ops/r45-production-20261207/prodenv/bin/python" -u "$D/diagnose.py"
systemctl --user show "$U" -p Result -p ExecMainStatus -p MemoryPeak -p CPUUsageNSec -p MemorySwapPeak
```

D12.json 的 family_order / stream_order 决定矩阵顺序，scene_counts 为「GT 总数、各族明确胜出数」。完整逐 GT 最大值向量 gt_maxima.jsonl.gz 留在主机，不上传逐图数据；列顺序同 D12.json，相同图内按标签行顺序，哈希见 complete.json。P2E2.json、P13E2.json 记录同簇和 GT 级阶段转移、最终匹配机会、各臂相同身份约束下的实际 AP 及严格 TP 变化。分数为百分数，差值单位 pp。计数器未列出的键为零。last_loss_after 表示最后一次仍命中的阶段，而非第一次丢失所在的阶段；混关联标记为代理证据，不推断潜在目标真实身份。

首次 a 在 R20 第 64 轮保存附近检测到全机内存 PSI some avg10=0.54%，按保护退出，未产生完整结果。待 CPU/内存 PSI 均回到 0.00、IO 0.16%、可用约 10 GiB 后恢复为 b；保持同一阈值，瞬时压力原地暂停、每 5 秒复查，重度内存压力仍终止，不再因暂停重算。b 的 CPU 与墙钟上限均压到 1200 秒，计入 a 仍不超总预算。重放至中断点的部分输入是唯一重复工作。保留两个进程实际回执。
