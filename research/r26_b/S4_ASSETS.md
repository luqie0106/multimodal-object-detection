# R26-B S4｜固定资产

协议 `d92aa4a9c9ba708efa704299df4e69b1cf8ed2a6` §6；S3 `22984cdaca21fd5d344c51b5ef2346faaae4cfcd`；执行源码 `009a6a95d045d735cf0508c9aa53b42252a7a92e`。复用原 H V16（manifest/truth/dimensions/R31 split 和 hgroups）及原 B1-T 锁定得分与 [S3 已核收账本](S3_ASSETS.md)。逐项输入摘要记录在 [结果 JSON](evidence/s4/result.json)。

天选目录 `/home/luqie/projects/mmd/runs/research/r26-b-s4-20261216-1059a/`，以下逐行数据留天选，不推 GitHub，不是生产包。

|文件|SHA256|语义|
|---|---|---|
|ranks_locked.npz|d4aedac123564510f182d1b6602930f3376d396fcc2683e2c59692cf142e68c4|读标签前锁定的两份 s,w 得分，以 stem、原 offset、类对齐；传递 S3 账本身份|
|new_ledger.npz|446b282082acfff9106e3f907e8ca8936296551752a8ccbaee9b51fae2d85771|两排序的图类 GT 认领、类内秩、图内名次、场景、严格 AP 包络与逐抽样 AP|
|[result.json](evidence/s4/result.json)|c2eb9f21f182c4920b0b1da281c8bd4a915516e99b64b4e07ebd4dea2d577222|两简单效应、J、97.5% 区间、逐类逐阈及精度包络；核对双端一致|

字段沿用 [S3](S3_ASSETS.md)，S/W 为 s/w，REF/M 为原来两组锁定分。正负包络可对同一次完整端点差加总，反转对不可逐对加成 AP。J 的 `ci975` 是唯一主推断区间；其它 95% 是冻结对照的描述性区间。
