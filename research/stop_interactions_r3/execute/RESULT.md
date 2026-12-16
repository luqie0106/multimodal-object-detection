# R3：RF 双种子 × Hybrid X — 工程阻断，未评分

**ENGINEERING_STOP；没有新的联合 AP、区间或科研裁决。** 按冻结协议 `69e3b9c06c7c8c0959fafa826dab181ac41afcda` 与实现 `f542a7998bc6a6f08f060f9ea8b02c0fc7a85d4f`，TX 原 FIFO 原子追加后，由 `mmd-rf2-hx-r3-20261216a.service` 独立接管。首张图的三族原始候选身份核验报 `base source mismatch`；未写出任何正式候选、没有通过首 32 图准入，未打开 B700 人工标签或运行 E05 正式评分。X1/X01/M01/U01、D/I 及救回、损伤和重复 FP 账本全部未产生，不能把未运行写成阴性。原 RF2、Hybrid X 及其历史结果不变。

## 静态归因

- [AP A 原实现](https://github.com/luqie0106/multimodal-object-detection/blob/fd723d9486eec70e402ad92c839b3d88f9aa9d59/research/ap_preservation/decode.py#L50-L72) 在分数过滤与 NMS 之前记录原生行号，`inputs` 将它作为 Y 最后一列；[RF2 历史基线加载](https://github.com/luqie0106/multimodal-object-detection/blob/38be73e30f6de12e4cc73c7642ef33f3089f1e63/research/rf_night/execute/score_b.py#L35-L45) 同样保存 `(family,raw_row)`。两个历史程序固定的 F/R0/D 候选 SHA、分数下限及 NMS 阈值一致。
- [本次桥接](https://github.com/luqie0106/multimodal-object-detection/blob/f542a7998bc6a6f08f060f9ea8b02c0fc7a85d4f/research/stop_interactions_r3/execute/prepare_decode.py#L66-L81) 用 `enumerate(v)` 过滤后的位置替代原生行号，尽管保留了旁路 lineage。两种 ID 在删行/排序后不能互换。这是已定位的接口错误；原日志没有逐字段差异，尚未独立确认两份 X/Y 的数值几何、分数及后续 WBF 重放完全一致，不把此次停止归因于新旧模型资产作用域变化，也不把其他核验预判为通过。
- **仅备选修复，未执行**：旧单源 Y 恢复原生行号；RF 合并仍只占一个 ×4 票，合成行单独使用确定性槽内身份，与成对/单例原生 lineage 无歧义对应。重新执行整行身份、顺序、W traces、首 32 图 SciPy 对照及资源准入，不忽略差异、不削弱门槛。需要另行授权，不自动重试。

## 资源和资产

| 项目 | 实测 |
|---|---:|
| 服务（北京时间） | 18:10:09–18:10:16，主进程约 7.756 s |
| 子服务真实退出 | 1，PID 0，未重新启动 |
| cgroup CPU | 7.429757 核秒（0.123829 核分钟） |
| 内存峰值 | 1,133,240,320 B（1.0554 GiB） |
| 退出快照目录 | 38,625 B，含日志和已固定代码 |
| GPU / swap | GPU 不可见，且全程 CPU 入口，无 GPU 锁；swap 上限 0 |

CPU6 单核、数值计算单线程，nice 19，idle I/O；RSS 限 3 GiB。服务 InvocationID `02704598918e4771beab7444bfe200b6`。FIFO 包装层在子服务终止后正常收口，记录 `done` 是包装层退出 0，不是实验通过。队列 `paused=false`，RF Full 和 ECDet Dense 的独立 hold 仍保留。无 GPU、H600、Test1000、生产、历史重复及 main 更改。

- TX 独立目录：`~/projects/mmd/runs/research/rf2-hx-r3-20261216a/`。
- [systemd、资源、FIFO、代码冻结与输出存在性回执](evidence/terminal-control.txt)（隐去用户聊天内部投递标识）。
- `joint-sealed.pkl` 只是空终端残件，0 B，SHA256 `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`，不能作输入资产。无 `admission.json`、`seal.json`、`result.json`、`joint-ledger.npz`。
