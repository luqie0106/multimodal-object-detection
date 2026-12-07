# R45 联合生产交付(2026-12-07):第一批 17 个 results.zip

配方来自 Codex 冻结的 30 条(`origin/work/r45-joint-production` 07e47a5,`production-recipes.json`),不改配方、不调参、不用 Test1000 选择任何东西。生产路径:R44 生产底座(20 路冻结流,Full=R34 权重 4,各版本 all-600 部署头)+ R45 组件经 WBF 追加(分数下限 .001 后类内 NMS .70,WBF IoU .75 avg,`make_pool`/`rerank_pool` 不变)。代码 `research/r45_production/produce.py`;R45 Test1000 导出 `research/r45/export_test1000.py`。

## 新增推理(同源只生成一次)
R45 Final(exported_last.pt,step 6300)与 Best(exported_best.pt,step 5244)各对 Test1000 官方 1000 张可见光图推理一次,FP32、1024、300 query×12 类、无 NMS;图片逐文件按 identity 校验哈希;未读标注。输出在天选 ext4:`runs/ops/r45-test1000-20261207/full-01/`,两阶段退出码 0。

## 环境与 V36 复现验收
R44 冻结的 Windows `fusion` 环境为 ensemble-boxes 1.0.11、numpy 1.26.4、scikit-learn 1.7.2、joblib 1.6.0、numba 0.67.0、scipy 1.15.3、pillow 12.2.0。天选现有 ltdetr 环境为 1.0.9 / 2.2.6 / 1.7.2 / 1.5.2 / 0.68.1,未改动。另建隔离 venv(`runs/ops/r45-production-20261207/prodenv`,按上述版本安装)用于生产。

| 环境 | 与已交付 R44 V36 results.zip 比较 |
|---|---|
| ltdetr(ensemble-boxes 1.0.9) | 1000 图均不同,43,549 行,35 行类别不同 |
| ltdetr + ensemble-boxes 1.0.11 | 与 1.0.9 逐字节相同,与参考同样不一致 |
| 隔离 venv(版本对齐) | 998/1000 张逐字节一致 |

因此 ensemble-boxes 1.0.9 与 1.0.11 之间没有数值差异,差异来自 numpy 等其余库。剩余 2 张图(`00000213`:第 93、94 行;`000222`:第 74、75 行)只是两行**同分**框的相邻互换:预测集合、坐标、类别、置信度、行数完全相同,不在第 100 名边界(第 100 名分数 .00155139 / .00141689),不涉及 Top100 成员(`evidence/r45_production_20261207/semantic_check.json`)。按用户确认的语义等价标准验收通过。

H600:隔离 venv 下用同一评分器重算冻结基线,V36 59.983360%(差 −1.9e-09)、V37 59.947048%(差 +2.6e-10),与 ltdetr 环境结果一致,一致性检查全部通过。

**Codex 联合评分是否受影响**:Codex 用的是 ltdetr 环境。上述基线数字在两套环境下相同(到 1e-9),且 1.0.9 与 1.0.11 输出相同,所以未见对 H600 分数的实质影响。但我没有在隔离环境下重算 Codex 的联合臂,这一点只是由基线一致推断。

## 已交付(17 个,均通过格式校验:1000 个 TXT、每图 ≤100 框、ZIP 完整、SHA256 在天选与 Mac 一致)
P1 V36 dual22、P2 V38 dual22、P3 V36 Final4、P4 V36 Best4、P5 V37 dual22、P7 V37 Best4、P11 V36 dual44、P12 V38 Final4、P13 V38 dual44、P16 V37 Final4、P22 V35 dual22、P23 V35 tau.05 R45、P24 V38 Best4、P27 V37 dual44、P28 V35 Best4、P29 V35 dual44、P30 V35 Final4。清单、哈希、头 SHA、H600 分数见 `evidence/r45_production_20261207/registry.json`;ZIP 本体在 Mac 的 `runs/delivery/r45-joint/`(git 忽略)与天选 `runs/ops/r45-production-20261207/delivery/`。H600 分数带历史选择偏差,不是泛化验证,微弱正向不称稳定增益。

## 未生成(13 个,需要新增 Test1000 缓存)
P6、P8、P9、P10、P14、P15、P17、P18、P19、P20、P21、P25、P26 依赖 L1024、A0、B3、R47 biasfix/actual 的 Test1000 候选,这些目前不存在。各需单独的 GPU 推理或 B3 流程,NOT RUN。


## 线上成绩与阶段性结案(用户回报)

第一批 17 个配方已全部线上提交:正式最佳由 60.1% 更新为 **60.4%**(P2、P3、P4、P13、P23),16 个超过原最佳,1 个持平。第七名 60.5%,下一阶段目标 60.6%。R45 新亲本的线上有效性得到验证。线上成绩只做归档,**不得**反向调整融合权重、阈值或训练配方。机器记录:`evidence/r45_production_20261207/online-scores.json`。

| 配方 | 底座/臂 | H600 % | 线上 % | results.zip SHA256 |
|---|---|---|---|---|
| P1 | V36/dual22 | 60.350 | 60.3 | `966716ace872e236` |
| P2 | V38/dual22 | 60.236 | 60.4 | `fb90ee57a40997f5` |
| P3 | V36/R45Final4 | 60.260 | 60.4 | `9eb275b966373204` |
| P4 | V36/R45Best4 | 60.347 | 60.4 | `1f4235dd7a37fcc3` |
| P5 | V37/dual22 | 60.264 | 60.3 | `da534f81243cc606` |
| P7 | V37/R45Best4 | 60.246 | 60.3 | `d66b69861973d226` |
| P11 | V36/dual44 | 60.197 | 60.3 | `d3e8da70dd2fc1f3` |
| P12 | V38/R45Final4 | 60.191 | 60.2 | `bd1566031d1ecc09` |
| P13 | V38/dual44 | 60.176 | 60.4 | `3bfb8e476988e526` |
| P16 | V37/R45Final4 | 60.157 | 60.2 | `ce652f4e9f5b7451` |
| P22 | V35/dual22 | 60.149 | 60.3 | `452a316e23d5a1bc` |
| P23 | V35/Tau005R45 | 60.143 | 60.4 | `d63d39a0a29c45e6` |
| P24 | V38/R45Best4 | 60.140 | 60.3 | `106353eb2f5c50d4` |
| P27 | V37/dual44 | 60.098 | 60.3 | `34d7fa9579ef685e` |
| P28 | V35/R45Best4 | 60.084 | 60.3 | `114cfae7ecdbe7d0` |
| P29 | V35/dual44 | 60.024 | 60.2 | `67f3ac2ffb5c9ce0` |
| P30 | V35/R45Final4 | 59.975 | 60.1 | `9cb05831be31e6c7` |

观察:H600 排序与线上排序并不一致(H600 最高的 P1 线上 60.3,线上 60.4 的 P2、P13、P23 H600 偏低),与 H600 带选择偏差、分差在 ±0.1 的噪声量级一致;不据此选择配方。

**证据边界**:联合配方的 H600 评分在 ltdetr 环境(numpy 2.2.6)完成,生产在对齐 R44 的隔离 venv 完成;只在 V36、V37 基线上确认两环境一致,没有对联合臂做跨环境独立重算,也不重启评分矩阵。V36 复现 998/1000 图逐字节一致,其余 2 图为同分相邻互换,按语义等价验收;跨平台兼容性研究到此结束,保留隔离环境 `runs/ops/r45-production-20261207/prodenv`。

**暂缓**:P6、P8、P9、P10、P14、P15、P17、P18、P19、P20、P21、P25、P26(缺 L1024/A0/B3/biasfix 的 Test1000 缓存),不补缓存,不删除任何已有资产。
