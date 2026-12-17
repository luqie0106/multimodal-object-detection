# Co-DINO Swin-L：局部 RPN NMS 类型恢复

原 #100 工程失败：BF16 autocast 下，RPN 解码框和算子返回为 FP32，而真实 MMCV `batched_nms` 的分级路径将其写入 BF16 score 缓冲。“Index put requires the source and destination dtypes match”。未更新模型、不是 OOM，不作科研阴性。原 CUDA reserved 峰 5.53 GiB，锁占 16.567207413s。失败场景保留，并已确认原 cgroup 清空、同一 GPU 回到12MiB/零计算进程。

仅在独立源码树的 RPN proposal suppression 入口关闭该局部 autocast 并将 box/score 提至 FP32。原已四舍五入的 BF16 分数精确提升，框、级别ID、NMS规则、阈值、保留数与排序契约不变；RPN 其他分支、注意力、loss、优化器、分辨率、训练权重和模型不变。不在共享 MMCV 修改全局行为。

在天选隔离原 MMDet 代码真实 CPU RPN 入口复验：96 和10,500个候选，分别覆盖非分级和分级路径。未修分级路径在混合dtype下精确复现线上异常；修后保留索引、原框及分数与等值FP32参照逐项完全一致，保留59/72框。CPU4.76核秒／墙7.30秒／RSS0.92GiB／零GPU。不是正式GPU准入。

原600s总限继续扣除16.567207413s，剩余583.432792587s；正式计算限548s、systemd硬运行时543s、内部训练准入截止515s，预留清理与验资产。CPU原1110s外层守护扣已知预检/原失败和本次复验共177.330475s，剩932.669525s；保持原动态 cgroup 至多12GiB RAM／8GiB swap、宿主至少2GiB入场冗余、系统压力退让、任务彻底清理后才释放原锁和传递真实终态。若设备不可验证，保留安全隔离，不自动重启或开启其他GPU计算。不启动长训，不读H600或Test1000，不租卡。

正式恢复授权 `Sentinel_6c461bda1fcc81918619cb8f1be76aa8`（续行 `Sentinel_cdda1c27f7fc819197cd59287af32e58`），已在原控制锁下真实追加 #118，紧跟 #117 RepPoints 恢复，登记时 #107 高分辨率仍运行，其他顺序现状不变。仅一次正式恢复，尚无新GPU准入结论。