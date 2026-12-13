# D · 同一 query 的末三层定位，2026-12-13

**裁决：不回退末层、不进生产、不专门申请补采。** 本次只做 CPU。C4 最后一步绝大多数边已经收敛，未找到可识别的严格 IoU 净收益。更早一层确实保有少量末层丢掉的命中，但损益混杂。此结果仅针对 C4 Final100 EMA 的既有 H600 子样本，不外推为所有检测器或全量 H600。

## 不是第一次查轨迹

- 本轮依据个人 origin/main@be960b409d8b6bc844e66e92fdab6b89837f9a19 的 AGENTS、R26 正式执行 §3–4、R27 交叉审查 §4/9、R35 §4/6、近期 N3。R26 控 LQE 后边误差相关 .346549，但固定分布融合 −.059694 pp；R27 已否决当时的相对选择/重排；R35 六列数据缺轨迹，不能据此断言后来也没采。R26 的 r26_native.py:22–35,142–144 仅存末层输出，不能跨模型拼接 query。
- 找到本地研究分支 research/decoder-trajectory-20261210@f9ed57f：docs/MMD_decoder_trajectory_20261210.md、research/decoder_trajectory/{capture,analyze}.py。旧结论是在历史 WBF 竞争对中，cxcywh 稳定度对原生相对融合框优势的条件一致率 .4521，打乱 .5753（146 对）。不重复这项分析。这次只检验**同一原生 query 换层坐标**，不重新做相对选框、融合或训练。
- 天选 runs/research/decoder-trajectory-20261210/{capture.npz,sample.json,gpu_receipt.json,analysis02/rows.jsonl} 已存 C4 Train1400 Final100 EMA（ce9127da…），FP32 b1 RGB1024，100 张/100 场景，折图数 17/16/24/25/18。历史前三图旁路等价。仅有零基 L3/4/5 框、末层累计角点 logits、末层类别 logits、Top300 的 query×class ID 与原生输出。不是 600 张。未在针对性核查范围发现另一套更大逐层缓存。
- 实测源码 runs/ops/r43-production/source/DEIM/engine/deim/dfine_decoder.py（fa21b40d…）:323–325,372–393,500–523。每层累加 FDR 增量，使用同一初始参考框，eval 到指定层即退；中间分类头与 LQE 并未逐层执行，deploy 还会裁头。检查的 DEIMv2 f005f50 deim_decoder.py:145–147,198–204、EdgeCrafter d8752b7 decoder.py:322–323,376–393（可共享分类头）与 LightlyTrain 0.18.0 dfine_decoder.py:447–449,548–571 也有提前退出或删头约束。RF-DETR 1.12.1 transformer.py:1473–1501，lwdetr.py:551–558,600 则是中间状态与坐标头，非同义 FDR，导出可只留末层。选 C4 因已有真实配对，不需要假定跨架构等价。

## 实测与边界

H600 子集 684 GT（tricycle 0，ball 1，boat 4）。末层原生坐标 clip、合法性、类内 NMS .70、统一 submit(cutoff,Top100)，固定 9,971 个身份/类别/分数及顺序。只加同 query 裁剪坐标的层间差，再裁剪；未触发无效框回退。统一 score_competition 重算逐阈值贪心 AP，缺类沿用原 12 类口径；不能拿子集绝对值与全量比。变化为百分点：

|对照|mAP50–95|AP50|AP75|AP90|AP95|
|---|---:|---:|---:|---:|---:|
|L5 基准 %|49.614712|71.754910|48.883415|26.739337|3.157619|
|L4 替代 Δ|0|0|0|0|0|
|L3 替代 Δ|+0.142404|−0.056527|+0.146614|−0.425195|+0.070907|
|仅末步反向且越过 L3 的边退回 L4 Δ|0|0|0|0|0|

- L3 的 mAP 正向仅 2/5 折（−.9685/−.1092/+.4668/−.0373/+.5218 pp）。仅 boat 就贡献 +.257838 pp，其他 11 类合计 −.115435 pp（原 12 类权重）。直接换算 L3 而非叠加位移的首稿为 +.143236 pp，AP75 +.154937；边界舍入影响一个 .75 命中，主判断不变。保留原生末框再加位移是与 E 一致的最终口径。
- 固定 L5 排序贪心 .50 匹配的 616 个同 query 同 GT（仅作机制诊断）。L4 相对 L5 在 .75/.90/.95 均无独占命中，故不能估计区分新增/损失的 AUC。L3 相对 L5 命中新增/损失分别 7/4、2/6、4/2。按所有固定候选每 GT 最好同类框覆盖则为 8/4、2/6、4/2。这不是 AP，也不涵盖基准 .50 未匹配的 query。
- 2,464 边中 2,382 边（96.67%）末步幅度缩小；1,391 同向、1,034 反向、39 至少一步为 0。按对应 GT 宽或高归一，JSON 顺序为 LTRB：左/上/右/下位移中位绝对值前步为 .0347/.0456/.0558/.0345%，末步 .00217/.00088/.00290/.00075%。L4/L5 更准的边各 1,222/1,204，38 平。唯一预定回退规则触发全池 244 框 246 边，其中匹配集 22 边，L4 更准 13，L5 更准 9；没有转化为 AP。
- 检验新增信息：历史 P1 具唯一关联的 753 个竞争样本中，734 行末层存在同类 .50 对象。沿用旧分数、尺寸、几何、分布、真实簇支持与质量等秩控制，再加入 EMA LQE 实际 MLP 对缓存末层角点的 CPU 复算值。跨场景同类互为最近邻、秩 RMS≤.2。以越过 L3 的距离除末层宽高、四边求和，比较是否能排序同一目标的 IoU(L4)−IoU(L5)：146 对，138 对信号打平，6 正确、2 错，一致率 .5137（平局算半）。区分样本不足；不证明不存在其他信号。LQE 按真实 ReLU、4×(top4+均值) 重建，非原 GPU 加值逐位复现；历史簇关联继承旧近似唯一匹配限制。
- 截止于原生单模型。没有强池 mAP、线上或逐层分类冲突的证据。现有角点 logits 不能反推层间类别 logits。没有访问 Test1000 或启动 GPU/训练。

## 共用补采旁路（仅储备）

若另行获批，沿用 f9ed57f capture.py 原装载、锁、预处理、抽样、前三图原生前后处理核验及 TopK 保存；去掉原 forward 文本替换和 trajectory/last_corners 读取，改用 inference_mode 下的 `o=observe(model.decoder, lambda:model(x), s, arrays)`（s 为 stem）。保持原生后处理和 _ids、_scores、_post_boxes、_logits，旧 _corners 从 _all_corners[-1] 取得。新增逐层 _boxes（归一化 cxcywh）、_all_corners（累计原生 logits）、_raw_logits / _all_logits（未加/已加本层 LQE）、_ref_initial、support、reg_scale。中间分类为 eval 隐状态旁读原生辅助头，不等于生产已执行的 logit 或各层同尺度校准。仅在未 deploy 的同一 C4 版本适用。

冻结后续问题：固定末层同一候选类及排序，在独立留出的其余 500 图中，报告 .75/.90/.95 同一目标命中得失，区分原始类别 logit 上升而 IoU 下降与 LQE 所致变化；不做阈值搜索。若严格阈值翻转仍稀少，或固定规则不能同时维持 mAP 与 AP90，不进入强池。暂不建议单独占卡，宜顺搭下一次已批准 C4 H600 导出。历史 GPU 100 图 20.45 s、峰值 allocated 632 MiB；含旁路及写盘预估 100 图 25–45 s、600 图约 2–4 分钟（非实测，旧 120s 上限仅适用 100 图，不直接套到 600）。同次采集给 D/E，不复跑第二份。

## CPU 复算回执

在天选项目根执行，HERE 指本目录复制到的独立可写目录；仅 lqe.npz 留临时目录不入 Git。

```sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=.
run() { nice -n 19 ionice -c3 .r45-envs/ltdetr/bin/python -B "$@"; }
run "$HERE/lqe.py" runs/research/decoder-trajectory-20261210 "$HERE/lqe.npz"
run "$HERE/trajectory_d.py" "$HERE"
run "$HERE/test_tap_cpu.py" "$HERE"
```

- CPU 单线程，实际 /usr/bin/time：EMA mmap 身份小读 1.78 s / 587288 KiB；LQE 1.85 s / 590148 KiB；几何首稿 1.59 s / 129416 KiB；统一位移及类别分解 1.79 s / 129200 KiB，见 trajectory_d.json；旁路合同 4.09 s / 812328 KiB。均退出 0，GPU 0，Swap 975 MiB 前后不变。E05、R38/R39 评分、NMS 及 submit 源文件与本轮 main 哈希一致。
- 合同真实 C4 EMA 解码器 + 合成 256 尺度特征，无检测器图像前向。原生与挂钩后 pred_boxes、pred_logits 逐值相同；三层框 3×300×4、分类 3×300×12、FDR 3×300×4×33、参考 300×4、support 33。仅证实 CPU 接口，非泛化或 GPU 结果。
