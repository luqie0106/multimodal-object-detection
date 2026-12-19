# #167 P2 MEDOID：真实释放顺位恢复（只备代码，人工暂停）

原批准的 LB 首次工程失败仍封存；不启动，不部署原路径，不运行模型/SAM，不改FIFO或框配方。新的单次恢复路径若将来批准为 p2-medoid-lb-realhs-20261218a-after-b-release；独立目录不覆盖旧回执。这个补丁**不是**本次实际执行许可，也不改主调度器。

## 事故和支持证据

- #166 正式B E20失败并由负责人明确原生 skip；队列编号越过只是**资源顺位释放**，不等价于成功、更没有E20资产。真实期末 fit-release SHA bd5b7d4af3bbcaf693b1eda8cd8ea37da2be00530f82def0b1074411b82c41be（exit1、gpu_released=true、apps=[]、milestone/forward=null）；原失败和用户批准 skip 的签证 SHA 313e96f9b8246d11160d6095083cca4035bc4353ff6a8461461d04df450dc906，负责人消息 Sentinel_b3ba125b4b1881918d1916ddb4639c7b。
- 旧 #167 run.py 先限 #166 status in done/failed，随后原区间再拒同一 skipped。第一次写入 ENGINEERING_STOP、实际 exit1，未创建独立 service 或任何有效运行阶段；外层 dispatcher 旧逻辑却以 0 “确认记账”，FIFO 写 done。这是**工程派发故障**，不是 Medoid 或 B E10 的性能失败。原 complete/service/spec SHA 分别是 9ee8e70322aee7be2704ea6e38595af679faa09102b07e9071ca3e065b1e5adc / 635c365293bbc20951f4241b2649078dca0bde16aaa72d32b94dbcd0ae8503ef / e3a335f6477725b2bf0de3978a763c2f5838b11abc1b531ee0307a8c5924e95e。
- 真实输入仅是 #157 原61.8 LB、L E6、B E10。两原生候选终态正常、report identity 和 bank SHA 对得上；B E10 checkpoint 8d6cbb8e…、候选 cd8727c1…，L E6 checkpoint 6df1872d…、候选 05fe1282…。算法、原生旁路、原LB完整1,000图逐行复现、冻结Medoid、仅SAM提示miss、Agree20/HS、原GPU/CPU/CPU guard和锚点校验不变；不读或替换失败的E20。

## 最小行为更改

1. 仅允许具体 #166 的 skipped 作为达到顺位，要求 exact已归档非零失败与真实 GPU release 证明，fit/export 的 PID/状态停止，共享 GPU 锁现场可取得。不能允许其他 skipped 任务，不能通用跳过，不能在先行未完成或其它FIFO仍running时抢跑。原 #167 失败 SHA 仍要核。保持后续任务先后关系。
2. 这份新 dispatcher 按工程或资源故障返回非零，而不是以“账目齐全”冒充成功。同时记录实际 complete SHA 和 dispatch_exit。主队列修复须区分业务已终止与成果成功；此补丁不更新调度器。
3. 第一次合计实际 CPU 3.033018895 s、墙3.0015201568603516 s（两者已含最初合成准备3 s）、GPU0；Live盘已确认最终旧目录实际分配122,880 B，首次回执63,741 B尚未包含自己、service与FIFO尾。再计本地小合成测试，扣4 CPU s、4墙s、128KiB保守余量；新有效总上限为1436 CPU s、1916墙s、GPU600s、磁盘429365657 B、9GiB RAM/no swap，CUDA reserved4.6GiB仍仅告警、正常锁与GPU资源门不动。B的开销不计Medoid。
4. 原FIFO的 retry 只接 failed/interrupted，而原 #167 已经被老外层记为 done 且其 stage receipt=0/无 resume_argv；不能用原命令重复执行。也不能把新恢复项尾部追加然后让 #169/#170 先跑；旧条目不编辑，要等主队列的失败隔离和独立恢复顺序方案另行确认，仍保持人工暂停。合成测试覆盖 named skipped release、假成功、锁占用/服务活跃、错误证据及并发拒绝。

本分支只保留补丁及接受条件，没有注册、部署生产环境或恢复计算。

## v2 原位的独立续跑入口

依负责人恢复准备授权 Sentinel_2c1ad6a8b63081918d6d3309501a269e，独立目录只安装冻结源码/已验证 spec，不登记或开启服务。原 #166/#167 物理号和任务记录保留。只有真实新行 recovery_of=原#167、logical_slot=167、attempt_ordinal=1 及 exact 授权/入口才能运行；按 v2 worker 的逻辑键放在旧 #167 后、#168原项及其恢复和#169/#170前。合成验证了实际物理尾部新增、逻辑仍先执行，不会把新尾部排列误当真正先进顺序。
