# R46 零训练诊断复现

报告：`docs/MMD_R46_RGBIR_autopsy.md`；精简结构化证据：`docs/evidence/r46/`。
原始结果和每次执行的源码快照在天选 `/home/luqie/projects/mmd/runs/ops/r46/`，
Mac 已取回的原件在 `runs/research/r46/`。运行输出受既有 `runs/` 忽略规则保护。

只使用现有 Linux 环境，不安装包、不改 R45 环境。冻结源码解压至 `/dev/shm` 后自动清理；
checkpoint、候选、日志、结果均在磁盘。上游 eager import 缺少 faster_coco_eval 时，
仅将未调用的数据集/评估器导入符号指向已有 pycocotools；不实例化 COCO evaluator。
评分使用项目原统一评分器。此兼容入口不能宣称为上游训练/评估器准入。

先读取 R45 更新日志与系统资源，再在天选仓库根目录运行；不要在 Mac 运行模型。
为避免覆盖已交付结果，以下复现使用新的独立目录：

```bash
stage=/home/luqie/projects/mmd/runs/ops/r46/replay-small
mkdir -p "$stage"
cp research/r46/diagnose.py "$stage/"
nohup bash research/r46/launch.sh "$stage" 2 0 \
  >"$stage/launcher.stdout.log" 2>"$stage/launcher.stderr.log" </dev/null &
# 读取 exit_code.txt、results/complete.json、resources.jsonl 后决定是否补测。
# 另6图使用新的 stage，launch.sh 后两个参数为 6 2，避免重复前两图。
```

`protocol.json` 固定样本、干预和停止规则。CPU affinity 为逻辑核6、7，两者属于不同物理核；
nice19、ionice idle、数值线程2、interop1、CUDA_VISIBLE_DEVICES空字符串。
watchdog仅终止R46：可用内存低于3GiB、自身RSS超过4GiB、R45连续5次更新耗时超过
启动前中位数的125%、或单次超过30分钟。R45进程与其亲和性不修改。

合并与评分命令（路径替换为新的复现实验目录）：

```bash
python -B research/r46/summarize.py \
  --attempt runs/ops/r46/cpu-02/results runs/ops/r46/cpu-03/results \
  --output runs/ops/r46/replay-merged

CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
  taskset -c 6,7 nice -n 19 ionice -c3 .r45-envs/ltdetr/bin/python -B research/r46/score_subset.py \
  --root /home/luqie/projects/mmd --diagnostics runs/ops/r46/replay-merged \
  --output runs/ops/r46/replay-score

# 复用已完成融合评分，仅计算尚缺的原生逐尺度干预AP。
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
  taskset -c 6,7 nice -n 19 ionice -c3 .r45-envs/ltdetr/bin/python -B research/r46/score_subset.py \
  --root /home/luqie/projects/mmd --diagnostics runs/ops/r46/replay-merged \
  --output runs/ops/r46/replay-native \
  --native-only-existing runs/ops/r46/replay-score/score_subset.json
```

实际执行记录：cpu-01在前向前因缺包退出1；cpu-02/03各退出0，共8图、2个checkpoint、5种干预，
无重复IR置零推理。score首次因新增的过严legacy候选几何检查退出1；保留原候选并复用原
WBF有效框处理后score-02退出0，未重新运行模型。原生补充评分退出0。
原始执行脚本在每个attempt保留；当前脚本额外补充隔离字段记录与合并完成标记，不应把
新字段误写成旧执行已经采集的数据。off尺度hook记录的是返回RGB前的原模块残差；
该尺度的实际注入为零。主报告只汇总actual模式的残差，不将off的hook残差当作有效注入。

`*-parameters.json` 的随机构造器距离不代表历史初始化距离；报告只使用确定常量初始化
距离、真实参数统计和优化器状态。Best不含optimizer；Final参数名按原分组代码及顺序重建，
逐组数量、逐参数moment形状均验证，但原checkpoint没有参数名字段。

8图AP不可外推H600。current21含Best自身，leave-Best-out20才用于考察它相对其他来源的互补；
这两组均是V30去Full代理。Full/V20训练内历史结果另列，不混作泛化证据。
本轮没有生产发布或正式训练授权动作。
