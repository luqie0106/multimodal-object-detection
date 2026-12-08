# MMD R13 实验台账

2026-11-28；正式最佳V06 54.2%保持不变。单位均为百分数/百分点，唯一比较基线F1+RT4=52.9839370%。完整源身份、配置、逐图结果、原始评分与退出状态位于`runs/val/mmd-r13-independent/`。未运行V06 H600迁移，未启动GPU。

| 实验 ID | mAP50–95 % | AP50 % | AP75 % | AP90 % | AP95 % | 相对 F1+RT4 pp |
|---|---:|---:|---:|---:|---:|---:|
| F1 | 49.8449 | 74.4142 | 54.5021 | 17.4653 | 5.9172 | -3.1391 |
| F1_RT4 | 52.9839 | 77.7664 | 57.6272 | 20.5966 | 5.9834 | +0.0000 |
| plain_single | 50.2411 | 76.2580 | 52.0171 | 19.8495 | 9.5124 | -2.7428 |
| native_single | 50.9771 | 76.8793 | 52.8563 | 20.2949 | 9.9689 | -2.0068 |
| plain_add | 50.8355 | 76.1199 | 56.3592 | 16.4416 | 5.5882 | -2.1484 |
| plain_budget | 53.1137 | 78.3873 | 57.3247 | 20.2166 | 5.7181 | +0.1297 |
| plain_replace_r0 | 50.7153 | 76.0057 | 56.0218 | 16.1650 | 5.6890 | -2.2687 |
| native_add | 50.7242 | 76.1188 | 56.2712 | 16.2815 | 4.8179 | -2.2598 |
| native_budget | 53.0870 | 78.4633 | 57.3125 | 20.2346 | 4.9186 | +0.1031 |
| native_replace_r0 | 50.5898 | 76.0427 | 55.9256 | 16.0011 | 4.9129 | -2.3941 |
| plain_budget_w0.5 | 52.7218 | 77.9682 | 57.0048 | 20.0674 | 5.2817 | -0.2622 |
| plain_budget_w2 | 53.7086 | 78.9875 | 58.0187 | 21.7296 | 5.8063 | +0.7246 |
| plain_budget_w4 | 53.9753 | 79.5093 | 58.3397 | 20.8720 | 6.3963 | +0.9914 |
| plain_budget_w8 | 53.5229 | 79.3607 | 57.1254 | 20.5402 | 7.1492 | +0.5390 |
| plain_add_w4 | 53.8945 | 79.1444 | 58.4221 | 20.5660 | 6.2554 | +0.9106 |
| plain_replace_RT | 52.3385 | 77.8816 | 57.2496 | 18.4061 | 5.8332 | -0.6454 |
| native_budget_w0.5 | 52.6825 | 78.0280 | 56.9661 | 20.0190 | 4.5410 | -0.3015 |
| native_budget_w2 | 53.5650 | 78.9703 | 57.8904 | 21.5390 | 5.0394 | +0.5811 |
| native_budget_w4 | 53.8902 | 79.5912 | 58.3016 | 20.6043 | 5.6310 | +0.9063 |
| native_budget_w8 | 53.4658 | 79.4612 | 57.0494 | 20.8798 | 6.1550 | +0.4818 |
| native_add_w4 | 53.7583 | 79.2167 | 58.3641 | 20.3935 | 5.4101 | +0.7744 |
| native_replace_RT | 52.2516 | 77.8579 | 57.2883 | 18.3092 | 5.0619 | -0.7323 |
| native_nms0.5_w1 | 53.8741 | 78.8344 | 58.0983 | 21.5853 | 6.4029 | +0.8901 |
| native_nms0.5_w4 | 54.6034 | 79.8715 | 59.0276 | 21.9695 | 6.9460 | +1.6195 |
| native_nms0.7_w1 | 53.8832 | 78.8511 | 58.1197 | 21.5827 | 6.4031 | +0.8992 |
| native_nms0.7_w4 | 54.6562 | 79.9129 | 59.0196 | 22.0259 | 6.9852 | +1.6723 |
| native_nms0.9_w1 | 53.7437 | 78.7295 | 57.9809 | 21.3164 | 6.1744 | +0.7598 |
| native_nms0.9_w4 | 54.4541 | 79.7914 | 58.7735 | 21.7807 | 6.7192 | +1.4702 |
| plain_nms.7_w4 | 54.6223 | 79.8680 | 58.9552 | 22.0266 | 6.9784 | +1.6384 |
| dual_D1_RT1 | 53.6465 | 79.4692 | 55.4689 | 22.2863 | 8.3532 | +0.6625 |
| dual_D2_RT1 | 53.4206 | 79.2828 | 55.6904 | 22.4280 | 7.5257 | +0.4367 |
| dual_D1_RT2 | 53.6438 | 79.3944 | 55.3195 | 23.5422 | 7.4212 | +0.6598 |
| no_RGBDT_D4_RT4 | 54.6610 | 79.8309 | 59.0704 | 21.7261 | 6.8957 | +1.6770 |
| YOLO3_D4_RT4 | 54.3347 | 79.2036 | 58.4161 | 24.0952 | 6.7945 | +1.3508 |
| trace_control | 54.6562 | 79.9129 | 59.0196 | 22.0259 | 6.9852 | +1.6723 |
| geo_no_DEIM | 54.1825 | 79.8333 | 58.3502 | 20.9261 | 6.3320 | +1.1986 |
| geo_DEIM_pick | 53.4211 | 80.2549 | 56.6836 | 19.8791 | 9.2964 | +0.4371 |
| geo_RT_pick | 53.0639 | 79.8377 | 56.0502 | 18.3173 | 5.8447 | +0.0799 |
| geo_family_equal | 54.2032 | 79.9039 | 58.7176 | 20.2364 | 6.3899 | +1.2192 |
| score_unique_model | 54.6891 | 79.9384 | 59.0723 | 22.0052 | 6.9676 | +1.7051 |
| oracle_geo | 62.2089 | 80.8756 | 68.5236 | 35.3233 | 18.6073 | +9.2250 |
| oracle_rank | 67.3140 | 87.8504 | 79.5687 | 31.6832 | 11.7987 | +14.3300 |
| native_query_unique_D4 | 54.6166 | 79.8504 | 58.9593 | 22.0244 | 6.9777 | +1.6327 |
| relative_D2_RT6 | 53.5214 | 79.2570 | 57.4373 | 20.5192 | 6.0039 | +0.5375 |
| relative_D6_RT2 | 53.8984 | 79.4506 | 58.6818 | 20.2769 | 6.2613 | +0.9145 |
| late_anchor_geometry | 53.3368 | 78.3571 | 57.9722 | 20.7016 | 6.0085 | +0.3529 |
| late_half_geometry | 53.4036 | 78.8101 | 57.2855 | 20.5997 | 6.9701 | +0.4196 |
| late_DEIM_geometry | 52.2269 | 78.6672 | 54.9519 | 19.0921 | 9.0152 | -0.7570 |

## 每项完整配置与结果路径

### F1

- config: `{"rw": 0}`
- 原始评分：`runs/val/mmd-r13-independent/ledger.json` → `F1`；预测：`runs/val/mmd-r13-independent/predictions/F1.json.gz`
- 预测 SHA256：`2ac02cf2a95def3ac3157c96561f6fa0cdf5623b3efa31aaadbb1459bf30cc44`；评分退出状态：0
- 证据层级：历史H600探索性；统计复核仅针对报告指定两方案

### F1_RT4

- config: `{}`
- 原始评分：`runs/val/mmd-r13-independent/ledger.json` → `F1_RT4`；预测：`runs/val/mmd-r13-independent/predictions/F1_RT4.json.gz`
- 预测 SHA256：`69e25327cbb0ed5a712d8ecb22c7b640bc14cb161749cd85bfdc6feb1c470482`；评分退出状态：0
- 证据层级：历史H600探索性；统计复核仅针对报告指定两方案

### plain_single

- config: `{"channels": [], "dw": 1, "rw": 0, "single": true, "source": "plain"}`
- 原始评分：`runs/val/mmd-r13-independent/ledger.json` → `plain_single`；预测：`runs/val/mmd-r13-independent/predictions/plain_single.json.gz`
- 预测 SHA256：`c63c6e1a6ce23aa02b9f03ea99937ce4740b38d49b977859798c6ffa19cb4f93`；评分退出状态：0
- 证据层级：历史H600探索性；统计复核仅针对报告指定两方案

### native_single

- config: `{"channels": [], "dw": 1, "rw": 0, "single": true, "source": "native"}`
- 原始评分：`runs/val/mmd-r13-independent/ledger.json` → `native_single`；预测：`runs/val/mmd-r13-independent/predictions/native_single.json.gz`
- 预测 SHA256：`5b4160ab06b422577e900466ce424fb88359532eca4c0c1df670ce005a9bdd7b`；评分退出状态：0
- 证据层级：历史H600探索性；统计复核仅针对报告指定两方案

### plain_add

- config: `{"dw": 1, "rw": 0, "source": "plain"}`
- 原始评分：`runs/val/mmd-r13-independent/ledger.json` → `plain_add`；预测：`runs/val/mmd-r13-independent/predictions/plain_add.json.gz`
- 预测 SHA256：`e915f82aa1ab9f3c846164918990483ec75b7c8f200f50eaba51ba9548b92cbb`；评分退出状态：0
- 证据层级：历史H600探索性；统计复核仅针对报告指定两方案

### plain_budget

- config: `{"budget": true, "dw": 1, "source": "plain"}`
- 原始评分：`runs/val/mmd-r13-independent/ledger.json` → `plain_budget`；预测：`runs/val/mmd-r13-independent/predictions/plain_budget.json.gz`
- 预测 SHA256：`71a5756b626683ca26b3db6e6c038906c301fbd264237db32d555b31616db110`；评分退出状态：0
- 证据层级：历史H600探索性；统计复核仅针对报告指定两方案

### plain_replace_r0

- config: `{"replace": "r0_1024", "source": "plain"}`
- 原始评分：`runs/val/mmd-r13-independent/ledger.json` → `plain_replace_r0`；预测：`runs/val/mmd-r13-independent/predictions/plain_replace_r0.json.gz`
- 预测 SHA256：`b27a66d51bd51a6cb8e3177fa96dc2185dfc3719ddc3a3053992e276ae366e1c`；评分退出状态：0
- 证据层级：历史H600探索性；统计复核仅针对报告指定两方案

### native_add

- config: `{"dw": 1, "rw": 0, "source": "native"}`
- 原始评分：`runs/val/mmd-r13-independent/ledger.json` → `native_add`；预测：`runs/val/mmd-r13-independent/predictions/native_add.json.gz`
- 预测 SHA256：`2fcddb150f125ba50ec4bab2dfe7e430e76954d0142da6a4e18acb4ccd213aa4`；评分退出状态：0
- 证据层级：历史H600探索性；统计复核仅针对报告指定两方案

### native_budget

- config: `{"budget": true, "dw": 1, "source": "native"}`
- 原始评分：`runs/val/mmd-r13-independent/ledger.json` → `native_budget`；预测：`runs/val/mmd-r13-independent/predictions/native_budget.json.gz`
- 预测 SHA256：`b89d73954fc7e23a448695c774d50766820094f67a6e3a1424c77bf7f88a2258`；评分退出状态：0
- 证据层级：历史H600探索性；统计复核仅针对报告指定两方案

### native_replace_r0

- config: `{"replace": "r0_1024", "source": "native"}`
- 原始评分：`runs/val/mmd-r13-independent/ledger.json` → `native_replace_r0`；预测：`runs/val/mmd-r13-independent/predictions/native_replace_r0.json.gz`
- 预测 SHA256：`e3ed2b9a4bb0a2dccbca84e87474e36b698b25f65155ee58824891768a4ae99b`；评分退出状态：0
- 证据层级：历史H600探索性；统计复核仅针对报告指定两方案

### plain_budget_w0.5

- config: `{"budget": true, "dw": 0.5, "source": "plain"}`
- 原始评分：`runs/val/mmd-r13-independent/ledger.json` → `plain_budget_w0.5`；预测：`runs/val/mmd-r13-independent/predictions/plain_budget_w0.5.json.gz`
- 预测 SHA256：`e1f8e907d424eb040f1fe62fad7dfcd86a8a8bd346c7f6a9e18024c6cb4ce443`；评分退出状态：0
- 证据层级：历史H600探索性；统计复核仅针对报告指定两方案

### plain_budget_w2

- config: `{"budget": true, "dw": 2, "source": "plain"}`
- 原始评分：`runs/val/mmd-r13-independent/ledger.json` → `plain_budget_w2`；预测：`runs/val/mmd-r13-independent/predictions/plain_budget_w2.json.gz`
- 预测 SHA256：`4c6a03c43f9e81ff0979e6d6825cc939348a1709c0e0b5f3cf71bb9f70666fd2`；评分退出状态：0
- 证据层级：历史H600探索性；统计复核仅针对报告指定两方案

### plain_budget_w4

- config: `{"budget": true, "dw": 4, "source": "plain"}`
- 原始评分：`runs/val/mmd-r13-independent/ledger.json` → `plain_budget_w4`；预测：`runs/val/mmd-r13-independent/predictions/plain_budget_w4.json.gz`
- 预测 SHA256：`dec65faf91e7a2583cfeab0c54488df314bc1aa6f16b4d76a3b4ac28a9793023`；评分退出状态：0
- 证据层级：历史H600探索性；统计复核仅针对报告指定两方案

### plain_budget_w8

- config: `{"budget": true, "dw": 8, "source": "plain"}`
- 原始评分：`runs/val/mmd-r13-independent/ledger.json` → `plain_budget_w8`；预测：`runs/val/mmd-r13-independent/predictions/plain_budget_w8.json.gz`
- 预测 SHA256：`0c3dc47a93e439d8fc86b10ab188947b3fe98283805486e1d14d0f84274018dd`；评分退出状态：0
- 证据层级：历史H600探索性；统计复核仅针对报告指定两方案

### plain_add_w4

- config: `{"dw": 4, "source": "plain"}`
- 原始评分：`runs/val/mmd-r13-independent/ledger.json` → `plain_add_w4`；预测：`runs/val/mmd-r13-independent/predictions/plain_add_w4.json.gz`
- 预测 SHA256：`527bad8882f93f65b49d91aa98e563a6674acae00b6d9275eb8fad03b7c58616`；评分退出状态：0
- 证据层级：历史H600探索性；统计复核仅针对报告指定两方案

### plain_replace_RT

- config: `{"dw": 4, "rw": 0, "source": "plain"}`
- 原始评分：`runs/val/mmd-r13-independent/ledger.json` → `plain_replace_RT`；预测：`runs/val/mmd-r13-independent/predictions/plain_replace_RT.json.gz`
- 预测 SHA256：`dfbfa093ac5a32b6846c41b0523026e613bc4782016117ea4ab07535585d3e78`；评分退出状态：0
- 证据层级：历史H600探索性；统计复核仅针对报告指定两方案

### native_budget_w0.5

- config: `{"budget": true, "dw": 0.5, "source": "native"}`
- 原始评分：`runs/val/mmd-r13-independent/ledger.json` → `native_budget_w0.5`；预测：`runs/val/mmd-r13-independent/predictions/native_budget_w0.5.json.gz`
- 预测 SHA256：`7b063cc21c7f635b8674ee3614ca45fc3195674bd2635ea5a0eb4ae7fcc975e2`；评分退出状态：0
- 证据层级：历史H600探索性；统计复核仅针对报告指定两方案

### native_budget_w2

- config: `{"budget": true, "dw": 2, "source": "native"}`
- 原始评分：`runs/val/mmd-r13-independent/ledger.json` → `native_budget_w2`；预测：`runs/val/mmd-r13-independent/predictions/native_budget_w2.json.gz`
- 预测 SHA256：`fcc555d63ca965b5305276b9c9ffd04b9ec67fd23b5b3b33dff84273fd194204`；评分退出状态：0
- 证据层级：历史H600探索性；统计复核仅针对报告指定两方案

### native_budget_w4

- config: `{"budget": true, "dw": 4, "source": "native"}`
- 原始评分：`runs/val/mmd-r13-independent/ledger.json` → `native_budget_w4`；预测：`runs/val/mmd-r13-independent/predictions/native_budget_w4.json.gz`
- 预测 SHA256：`77852e25b9ee1560a13afb040617752e80f7036898ef18cb11ec2cb40b5f7972`；评分退出状态：0
- 证据层级：历史H600探索性；统计复核仅针对报告指定两方案

### native_budget_w8

- config: `{"budget": true, "dw": 8, "source": "native"}`
- 原始评分：`runs/val/mmd-r13-independent/ledger.json` → `native_budget_w8`；预测：`runs/val/mmd-r13-independent/predictions/native_budget_w8.json.gz`
- 预测 SHA256：`ae89db8f653bc62b32cb0270d8edabea5d77b9fd7887e00591d42a30261149bc`；评分退出状态：0
- 证据层级：历史H600探索性；统计复核仅针对报告指定两方案

### native_add_w4

- config: `{"dw": 4, "source": "native"}`
- 原始评分：`runs/val/mmd-r13-independent/ledger.json` → `native_add_w4`；预测：`runs/val/mmd-r13-independent/predictions/native_add_w4.json.gz`
- 预测 SHA256：`be6ba84816d1811e18a422c784c3932aa8d537050fff4451dfce914553c51439`；评分退出状态：0
- 证据层级：历史H600探索性；统计复核仅针对报告指定两方案

### native_replace_RT

- config: `{"dw": 4, "rw": 0, "source": "native"}`
- 原始评分：`runs/val/mmd-r13-independent/ledger.json` → `native_replace_RT`；预测：`runs/val/mmd-r13-independent/predictions/native_replace_RT.json.gz`
- 预测 SHA256：`0891b403a6dab84b2aadb42f8908b5c978eb4d77eccbec68d826badffb686f3b`；评分退出状态：0
- 证据层级：历史H600探索性；统计复核仅针对报告指定两方案

### native_nms0.5_w1

- config: `{"budget": true, "dw": 1, "nt": 0.5, "source": "native"}`
- 原始评分：`runs/val/mmd-r13-independent/ledger.json` → `native_nms0.5_w1`；预测：`runs/val/mmd-r13-independent/predictions/native_nms0.5_w1.json.gz`
- 预测 SHA256：`6141ab3e6b18c405fee6618db323975c721edd447b107d376ed77900aa206d21`；评分退出状态：0
- 证据层级：历史H600探索性；统计复核仅针对报告指定两方案

### native_nms0.5_w4

- config: `{"budget": true, "dw": 4, "nt": 0.5, "source": "native"}`
- 原始评分：`runs/val/mmd-r13-independent/ledger.json` → `native_nms0.5_w4`；预测：`runs/val/mmd-r13-independent/predictions/native_nms0.5_w4.json.gz`
- 预测 SHA256：`8fce27502227901ef14e27b2bc40feaeeda14bba553c471e11de59a1cc142010`；评分退出状态：0
- 证据层级：历史H600探索性；统计复核仅针对报告指定两方案

### native_nms0.7_w1

- config: `{"budget": true, "dw": 1, "nt": 0.7, "source": "native"}`
- 原始评分：`runs/val/mmd-r13-independent/ledger.json` → `native_nms0.7_w1`；预测：`runs/val/mmd-r13-independent/predictions/native_nms0.7_w1.json.gz`
- 预测 SHA256：`a1b9968620c5b2d517436be7e3983db3acfcb887f28322df4796df2736e4f792`；评分退出状态：0
- 证据层级：历史H600探索性；统计复核仅针对报告指定两方案

### native_nms0.7_w4

- config: `{"budget": true, "dw": 4, "nt": 0.7, "source": "native"}`
- 原始评分：`runs/val/mmd-r13-independent/ledger.json` → `native_nms0.7_w4`；预测：`runs/val/mmd-r13-independent/predictions/native_nms0.7_w4.json.gz`
- 预测 SHA256：`1e444226f3ebc854b27b7c13bd1da0232a740cf02ab8b1a67226c7014905a002`；评分退出状态：0
- 证据层级：历史H600探索性；统计复核仅针对报告指定两方案

### native_nms0.9_w1

- config: `{"budget": true, "dw": 1, "nt": 0.9, "source": "native"}`
- 原始评分：`runs/val/mmd-r13-independent/ledger.json` → `native_nms0.9_w1`；预测：`runs/val/mmd-r13-independent/predictions/native_nms0.9_w1.json.gz`
- 预测 SHA256：`66ce45e6dbb94eedabde36866b2d96ae0791ccb8a88238d4b3d2c4a17a12de43`；评分退出状态：0
- 证据层级：历史H600探索性；统计复核仅针对报告指定两方案

### native_nms0.9_w4

- config: `{"budget": true, "dw": 4, "nt": 0.9, "source": "native"}`
- 原始评分：`runs/val/mmd-r13-independent/ledger.json` → `native_nms0.9_w4`；预测：`runs/val/mmd-r13-independent/predictions/native_nms0.9_w4.json.gz`
- 预测 SHA256：`88a6c529214c7136b564f6f38171522fd18419fb841d369a9087aa5799dc4e8b`；评分退出状态：0
- 证据层级：历史H600探索性；统计复核仅针对报告指定两方案

### plain_nms.7_w4

- config: `{"budget": true, "dw": 4, "nt": 0.7, "source": "plain"}`
- 原始评分：`runs/val/mmd-r13-independent/ledger.json` → `plain_nms.7_w4`；预测：`runs/val/mmd-r13-independent/predictions/plain_nms.7_w4.json.gz`
- 预测 SHA256：`0ffd15c8014ee8302f946667f67505c3fb9954192deb1d7e3c4fdb754fa62134`；评分退出状态：0
- 证据层级：历史H600探索性；统计复核仅针对报告指定两方案

### dual_D1_RT1

- config: `{"channels": [], "dw": 1, "nt": 0.7, "rw": 1, "source": "native"}`
- 原始评分：`runs/val/mmd-r13-independent/ledger.json` → `dual_D1_RT1`；预测：`runs/val/mmd-r13-independent/predictions/dual_D1_RT1.json.gz`
- 预测 SHA256：`6fbb3ec8f79cec976ce3571e071e14f588778a4f81db14f7fb2c3551ed3a7440`；评分退出状态：0
- 证据层级：历史H600探索性；统计复核仅针对报告指定两方案

### dual_D2_RT1

- config: `{"channels": [], "dw": 2, "nt": 0.7, "rw": 1, "source": "native"}`
- 原始评分：`runs/val/mmd-r13-independent/ledger.json` → `dual_D2_RT1`；预测：`runs/val/mmd-r13-independent/predictions/dual_D2_RT1.json.gz`
- 预测 SHA256：`79f59c455511a21ebd5a51ff054322f6fc2300f770f1c00cbf7f89e387965281`；评分退出状态：0
- 证据层级：历史H600探索性；统计复核仅针对报告指定两方案

### dual_D1_RT2

- config: `{"channels": [], "dw": 1, "nt": 0.7, "rw": 2, "source": "native"}`
- 原始评分：`runs/val/mmd-r13-independent/ledger.json` → `dual_D1_RT2`；预测：`runs/val/mmd-r13-independent/predictions/dual_D1_RT2.json.gz`
- 预测 SHA256：`e4614e19237e2e238029523771f60f21779af3d0957b6d9c74b58e18161a4139`；评分退出状态：0
- 证据层级：历史H600探索性；统计复核仅针对报告指定两方案

### no_RGBDT_D4_RT4

- config: `{"budget": true, "channels": ["b2long_1024", "b1152", "b1024_flip", "r0_1024", "r1_1280", "r1_1280_flip", "r1_1536", "r1_tiles_2x2", "b2long_1280"], "dw": 4, "nt": 0.7, "source": "native"}`
- 原始评分：`runs/val/mmd-r13-independent/ledger.json` → `no_RGBDT_D4_RT4`；预测：`runs/val/mmd-r13-independent/predictions/no_RGBDT_D4_RT4.json.gz`
- 预测 SHA256：`dba37a1bec351bd512d86d1fecfadded5ded6be03f1c7fb9df81700085823f81`；评分退出状态：0
- 证据层级：历史H600探索性；统计复核仅针对报告指定两方案

### YOLO3_D4_RT4

- config: `{"budget": true, "channels": ["r0_1024", "r1_1280", "b2long_1024"], "dw": 4, "nt": 0.7, "source": "native"}`
- 原始评分：`runs/val/mmd-r13-independent/ledger.json` → `YOLO3_D4_RT4`；预测：`runs/val/mmd-r13-independent/predictions/YOLO3_D4_RT4.json.gz`
- 预测 SHA256：`a2403c0a117129f65af21756379968386cbb43ba641987de5482111a76590214`；评分退出状态：0
- 证据层级：历史H600探索性；统计复核仅针对报告指定两方案

### trace_control

- config: `{"GT_oracle": false, "fixed_cluster_membership": true, "mode": "trace_control", "probe": {"budget": true, "dw": 4, "nt": 0.7, "source": "native"}}`
- 原始评分：`runs/val/mmd-r13-independent/ledger.json` → `trace_control`；预测：`runs/val/mmd-r13-independent/predictions/trace_control.json.gz`
- 预测 SHA256：`1e444226f3ebc854b27b7c13bd1da0232a740cf02ab8b1a67226c7014905a002`；评分退出状态：0
- 证据层级：历史H600探索性；统计复核仅针对报告指定两方案

### geo_no_DEIM

- config: `{"GT_oracle": false, "fixed_cluster_membership": true, "mode": "geo_no_DEIM", "probe": {"budget": true, "dw": 4, "nt": 0.7, "source": "native"}}`
- 原始评分：`runs/val/mmd-r13-independent/ledger.json` → `geo_no_DEIM`；预测：`runs/val/mmd-r13-independent/predictions/geo_no_DEIM.json.gz`
- 预测 SHA256：`8683aa857452e109a1613c4fb827b9da26419d4d18de861b1e2aef19f32801bb`；评分退出状态：0
- 证据层级：历史H600探索性；统计复核仅针对报告指定两方案

### geo_DEIM_pick

- config: `{"GT_oracle": false, "fixed_cluster_membership": true, "mode": "geo_DEIM_pick", "probe": {"budget": true, "dw": 4, "nt": 0.7, "source": "native"}}`
- 原始评分：`runs/val/mmd-r13-independent/ledger.json` → `geo_DEIM_pick`；预测：`runs/val/mmd-r13-independent/predictions/geo_DEIM_pick.json.gz`
- 预测 SHA256：`3770aacf3d73145ffc2206ea7c9515e11865fe0fe5ab5380971f7c3e342dedbf`；评分退出状态：0
- 证据层级：历史H600探索性；统计复核仅针对报告指定两方案

### geo_RT_pick

- config: `{"GT_oracle": false, "fixed_cluster_membership": true, "mode": "geo_RT_pick", "probe": {"budget": true, "dw": 4, "nt": 0.7, "source": "native"}}`
- 原始评分：`runs/val/mmd-r13-independent/ledger.json` → `geo_RT_pick`；预测：`runs/val/mmd-r13-independent/predictions/geo_RT_pick.json.gz`
- 预测 SHA256：`6765955714524b5bac8a4dd4f53d2943af0c1f72d34f7a8a026455a826951cb7`；评分退出状态：0
- 证据层级：历史H600探索性；统计复核仅针对报告指定两方案

### geo_family_equal

- config: `{"GT_oracle": false, "fixed_cluster_membership": true, "mode": "geo_family_equal", "probe": {"budget": true, "dw": 4, "nt": 0.7, "source": "native"}}`
- 原始评分：`runs/val/mmd-r13-independent/ledger.json` → `geo_family_equal`；预测：`runs/val/mmd-r13-independent/predictions/geo_family_equal.json.gz`
- 预测 SHA256：`6f69bb4f8ecddc38fc6f37ac2438094d3414f10f3f705ead137784254231b0da`；评分退出状态：0
- 证据层级：历史H600探索性；统计复核仅针对报告指定两方案

### score_unique_model

- config: `{"GT_oracle": false, "fixed_cluster_membership": true, "mode": "score_unique_model", "probe": {"budget": true, "dw": 4, "nt": 0.7, "source": "native"}}`
- 原始评分：`runs/val/mmd-r13-independent/ledger.json` → `score_unique_model`；预测：`runs/val/mmd-r13-independent/predictions/score_unique_model.json.gz`
- 预测 SHA256：`c7f2686d90504b81cbfc8ade8e0eaa1723934c7c54c0fd368de45120fd0539ef`；评分退出状态：0
- 证据层级：历史H600探索性；统计复核仅针对报告指定两方案

### oracle_geo

- config: `{"GT_oracle": true, "fixed_cluster_membership": true, "mode": "oracle_geo", "probe": {"budget": true, "dw": 4, "nt": 0.7, "source": "native"}}`
- 原始评分：`runs/val/mmd-r13-independent/ledger.json` → `oracle_geo`；预测：`runs/val/mmd-r13-independent/predictions/oracle_geo.json.gz`
- 预测 SHA256：`e99ede6888348c297d6e897fbc54daa146ff5a5386420e0ae1ec3b0cb0b0bf9c`；评分退出状态：0
- 证据层级：使用GT的诊断上界，不可部署

### oracle_rank

- config: `{"GT_oracle": true, "fixed_cluster_membership": true, "mode": "oracle_rank", "probe": {"budget": true, "dw": 4, "nt": 0.7, "source": "native"}}`
- 原始评分：`runs/val/mmd-r13-independent/ledger.json` → `oracle_rank`；预测：`runs/val/mmd-r13-independent/predictions/oracle_rank.json.gz`
- 预测 SHA256：`f49a33b589918fc12ee4d0e99206dd7e3f89c1c821f2884c892d71876c71a762`；评分退出状态：0
- 证据层级：使用GT的诊断上界，不可部署

### native_query_unique_D4

- config: `{"YOLO_budget": 7, "dw": 4, "nms": 0.7, "query_class_policy": "keep maximum score per exact xywh", "rw": 4, "source": "native"}`
- 原始评分：`runs/val/mmd-r13-independent/ledger.json` → `native_query_unique_D4`；预测：`runs/val/mmd-r13-independent/predictions/native_query_unique_D4.json.gz`
- 预测 SHA256：`ea971c303d0229a8ad34bd610cfab469f8e5e8a805603f2e76ae4d43c2e84544`；评分退出状态：0
- 证据层级：历史H600探索性；统计复核仅针对报告指定两方案

### relative_D2_RT6

- config: `{"YOLO_budget": 7, "dw": 2, "heterogeneous_budget": 8, "rw": 6, "source": "plain"}`
- 原始评分：`runs/val/mmd-r13-independent/ledger.json` → `relative_D2_RT6`；预测：`runs/val/mmd-r13-independent/predictions/relative_D2_RT6.json.gz`
- 预测 SHA256：`a21c5a8db4d2b5c0741bbded24273b2ae3bb4f33384a4bf2567a7f6817e93b16`；评分退出状态：0
- 证据层级：历史H600探索性；统计复核仅针对报告指定两方案

### relative_D6_RT2

- config: `{"YOLO_budget": 7, "dw": 6, "heterogeneous_budget": 8, "rw": 2, "source": "plain"}`
- 原始评分：`runs/val/mmd-r13-independent/ledger.json` → `relative_D6_RT2`；预测：`runs/val/mmd-r13-independent/predictions/relative_D6_RT2.json.gz`
- 预测 SHA256：`f9d33f317c206d6d4ef296196de8d1ccb94f950c565b0c1faf92188ef48b7f6d`；评分退出状态：0
- 证据层级：历史H600探索性；统计复核仅针对报告指定两方案

### late_anchor_geometry

- config: `{"DEIM": "native NMS .7", "algorithm": "anchor-preserving one-to-one residual fusion", "geometry_beta": 0, "match_iou": 0.75, "matched_score": "unchanged F1+RT4", "unmatched_DEIM_score_factor": 0.25}`
- 原始评分：`runs/val/mmd-r13-independent/ledger.json` → `late_anchor_geometry`；预测：`runs/val/mmd-r13-independent/predictions/late_anchor_geometry.json.gz`
- 预测 SHA256：`25677fe651ca335195bbdf42855055931b7728423b019118b0fa8f90fc90f567`；评分退出状态：0
- 证据层级：历史H600探索性；统计复核仅针对报告指定两方案

### late_half_geometry

- config: `{"DEIM": "native NMS .7", "algorithm": "anchor-preserving one-to-one residual fusion", "geometry_beta": 0.5, "match_iou": 0.75, "matched_score": "unchanged F1+RT4", "unmatched_DEIM_score_factor": 0.25}`
- 原始评分：`runs/val/mmd-r13-independent/ledger.json` → `late_half_geometry`；预测：`runs/val/mmd-r13-independent/predictions/late_half_geometry.json.gz`
- 预测 SHA256：`36ed18e84f01926403328b5fb85ff55ced66f13f4c3c71433caa4f9cfaa20f2f`；评分退出状态：0
- 证据层级：历史H600探索性；统计复核仅针对报告指定两方案

### late_DEIM_geometry

- config: `{"DEIM": "native NMS .7", "algorithm": "anchor-preserving one-to-one residual fusion", "geometry_beta": 1, "match_iou": 0.75, "matched_score": "unchanged F1+RT4", "unmatched_DEIM_score_factor": 0.25}`
- 原始评分：`runs/val/mmd-r13-independent/ledger.json` → `late_DEIM_geometry`；预测：`runs/val/mmd-r13-independent/predictions/late_DEIM_geometry.json.gz`
- 预测 SHA256：`3b0a980b3368c42a9366dd56f03c114b94aebb0d84e2cca0d998544e3afe63e5`；评分退出状态：0
- 证据层级：历史H600探索性；统计复核仅针对报告指定两方案

## 共同契约与源身份

F1十二路权重[.5,1,.5,1,1,.5,1,2,1,1,.5,1]，顺序与冻结配置一致；RT raw来自注册SHA，类别内NMS .70。所有budget=True配方YOLO预算11-D，RT按config；WBF IoU .75，avg置信度、allows_overflow=False，conf>.001，最终top100。配置中source plain/native对应R12同一最终epoch100 EMA，原始SHA/报告见reproduction.json。特殊geometry/late配方精确定义以脚本和主报告为准，不能把省略字段解释为参数自由度。

V06原始模型组成及8路补充清单见v06_transfer_plan.json；生产配置未修改。全量训练具体配方见mmd_r13_deim_full_proposal.json，尚需独立full适配和Windows准入。首轮研究停止，剩余问题转为有限迁移/训练实验。

## 2026-11-28 V08 决策修订

结束DEIM CPU搜索。V08固定F3×7/11、RTfull1024权重4、DEIM1400最终EMA Native/NMS.70权重4、WBF.75，总15。V06重叠H600仅低优先级机制诊断，不能据N4退化否决V08。R1-full四路已拉回缓存保留，暂不补剩余四路。全量训练优先级等待RF独立留出成果，V08非唯一准入。工程命令见MMD_R13_V08_execution.md。
