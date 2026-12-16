# R31-S 资产

天选 `~/projects/mmd/runs/research/r31-signature-20261216a/`。历史输入位于原目录：[来源与 SHA256](evidence/a/identity.json)，只从 R27 actions 读取原行、图、折、W0 与 J 边界，不读取已拟合的动作。历史报告和生产目录无更改。全部新增大表保留在天选：[字节数与 SHA256](evidence/a/assets.txt)。仅供受权科研核对，所有证书都依赖 GT，不可作为推理输入。

* `signature.npz`：`row,scene` 映射原 V。`code,changed,inside` 为 13,071×9，0 不动，1–8 原动作（横后纵，轴内 T+、T−、S+、S−）；code 1=W、−1=N、0=U；changed 相对 W0 签名有变化；inside 取 XYXY 原始请求点，而签名用 E05 XYWH 回读值。`local_gain` 为 V×8×10；`local_required` 为 V×10，表示原位存在可救回且 J 内任一可用 GT 都不达标。`full_rescue,same_required,by_rank_required` 为原 GT×十档旧 PAIR 新增命中、同席及不晚于其排名的必要性。真值见证坐标不落盘，按源码可确定性复核。
* `paths.npz`：`upper_F,upper_notN,upper_W,upper_Jrelax` 为 70,000×10 逐席新增前缀消费数；`path_F,path_W` 为 70,000 席原菜单动作编号；`match_*` 为原 GT×十档对应行号，未获匹配为 −1。W 的动作来自原菜单并有等效 J 内签名见证，**并非该原动作本身一定在 J 内**。
* `bounds.npz`：`names,AP,W0` 全部证书与原基准，轴为类、全量/600 场景复样/五折、原十阈值。`gap_upper,signature_lower,broad_lower` 对应两个必要性命题的上、下约束。
* 运行参考：[部署](dispatch.sh) [受控执行](run.sh) [入口](r31.py) [资源](evidence/a/service.txt)。`active/exited` 是成功结束的一次性服务保留状态，不代表还在算。
