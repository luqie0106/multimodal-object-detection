# R30-P 资产与复现

所有结果仅归因于已冻结的 B700 排序、席位与五个已执行臂。原十档 AP 不变；几何源均锁定在 [R29-O](../r29/ASSETS.md)。实际签名见 [identity.json](evidence/a/identity.json)，TX 保存新增大表，Git 保留 [大表签名](evidence/a/assets.txt)。

* `critical_points.npz`：每臂每类一个 `<arm>_<class_id>` 数组，每行按次序为 W0 平铺行号、全局 GT 号、开下界、闭上界。在 $(.475,.975]$ 内 GT 归属视阈值落入哪些区间而定。对任一合法门槛选 `lo < t <= hi`，还原原类内稳定分数顺序，即得该臂命中集合。`names` 是臂顺序、`stems` 为原图名顺序、`thresholds` 为原正式十档。无新分类或部署动作。
* `local.npz`：`row,pi` 为 V 行号及旧建议；`continuous,official` 各为 V×8 单行动作、原 W0 前缀下相对不动的阈值命中率差，连续为半档积分，正式为十档均值；`D,E` 取自原建议同模式的奇、偶两部分。不得作为无标签推断输入。
* `components.npz`：各臂固定前缀、最终召回和 AP 项与原正式值；原 p×q 的两部分均方误差价差。顺序为 1 个全量、600 个场景重抽样、5 个折。C、P 仅做全量/五折连续 AP 描述，其连续 AP 未安排的重抽样以 NaN 记载，不作为零或负值。
* `integral_admission.json` 为计算余量决策；`result.json` 含门与结论。`service.txt` 使用完整 systemd cgroup 核时；`receipt.txt` 为退出前快照，不能重复加总。`source.sha256` 校验的是执行版本的四个源文件。
