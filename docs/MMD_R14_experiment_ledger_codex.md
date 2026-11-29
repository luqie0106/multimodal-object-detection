# MMD R14 Codex Sol 实验台账

2026-11-28。仅本地CPU、Train1400候选与历史H600；正式比赛V08 55.2%不变。唯一比较锚点V08配方代理54.65620316777892%。数值为百分数，增益为百分点。

RF原始顺序单模用于精确验收；其他融合和统计统一历史清单顺序。表中包括复现控制和oracle；oracle不可部署，所有H600结果有历史选择限制。完整方法与决策见独立研究报告。

| 实验 ID | mAP50–95 % | AP50 % | AP75 % | AP90 % | AP95 % | Δ V08 pp |
|---|---:|---:|---:|---:|---:|---:|
| saved_V08 | 54.656203 | 79.912943 | 59.019555 | 22.025873 | 6.985174 | +0.000000 |
| V08 | 54.656203 | 79.912943 | 59.019555 | 22.025873 | 6.985174 | +0.000000 |
| RF_Best | 53.494190 | 80.403817 | 55.207280 | 23.726476 | 8.663431 | -1.162013 |
| RF_Final | 51.944027 | 79.256630 | 53.015591 | 21.489333 | 8.140893 | -2.712176 |
| add_B4 | 56.195322 | 81.421657 | 60.066518 | 23.745203 | 7.345459 | +1.539118 |
| budget_B4 | 56.235675 | 81.839966 | 60.023601 | 22.564364 | 8.454229 | +1.579472 |
| replace_RT_B4 | 55.714902 | 80.929917 | 60.497908 | 22.816535 | 7.012153 | +1.058699 |
| replace_D_B4 | 55.447337 | 81.129219 | 59.706549 | 22.591617 | 5.593664 | +0.791133 |
| replace_Y_B7 | 54.849869 | 81.687676 | 56.862455 | 22.978537 | 6.731764 | +0.193666 |
| hetero_equal | 54.697860 | 81.395917 | 57.126905 | 21.998399 | 7.665282 | +0.041656 |
| budget_Final4 | 56.350451 | 81.822682 | 59.622767 | 24.240693 | 7.702318 | +1.694248 |
| budget_B2_F2 | 56.216843 | 81.849547 | 59.649140 | 23.755380 | 7.573113 | +1.560639 |
| RF_Best_DEIM | 53.149197 | 79.803705 | 56.343696 | 21.185891 | 7.791218 | -1.507006 |
| RF_Best_RT | 53.127734 | 80.544934 | 54.951034 | 20.064552 | 4.854500 | -1.528469 |
| RF_Best_original_order | 53.487669 | 80.402469 | 55.199105 | 23.721438 | 8.637602 | -1.168535 |
| RF_Final_original_order | 51.949562 | 79.267522 | 53.020269 | 21.487171 | 8.124890 | -2.706642 |
| ablate_Y | 54.356425 | 80.914705 | 56.382572 | 21.744758 | 5.942339 | -0.299778 |
| ablate_T | 55.803759 | 81.742939 | 59.804235 | 23.114678 | 7.582229 | +1.147556 |
| ablate_D | 55.214974 | 81.341992 | 58.561794 | 22.241569 | 5.854955 | +0.558771 |
| ablate_F | 54.775138 | 79.931155 | 58.291264 | 22.788209 | 8.037213 | +0.118935 |
| strong_rf_nms | 56.592890 | 81.889167 | 59.805003 | 24.732966 | 8.598867 | +1.936687 |
| strong_Y3views | 55.638425 | 81.468259 | 59.022870 | 23.972492 | 6.438150 | +0.982222 |
| weighted_pool_NMS | 53.366200 | 80.299839 | 55.366954 | 20.605462 | 7.782757 | -1.290003 |
| budget_B4_NMS | 56.547372 | 81.862179 | 60.148842 | 23.308751 | 9.108886 | +1.891169 |
| budget_B2_F2_NMS | 56.662042 | 81.905198 | 60.151950 | 24.647696 | 8.750750 | +2.005838 |
| trace | 56.662042 | 81.905198 | 60.151950 | 24.647696 | 8.750750 | +2.005838 |
| geo_RF_pick | 55.386202 | 81.720051 | 58.627528 | 23.743016 | 8.767131 | +0.729999 |
| geo_RF_half | 56.515953 | 81.843804 | 59.802642 | 25.589835 | 8.998613 | +1.859749 |
| geo_no_Y | 56.522855 | 81.987095 | 59.725857 | 24.620453 | 8.441720 | +1.866652 |
| geo_medoid | 55.962592 | 81.738701 | 58.451632 | 24.416981 | 8.393420 | +1.306388 |
| score_unique_model | 56.659665 | 81.906354 | 60.181763 | 24.655819 | 8.845784 | +2.003462 |
| score_agreement | 56.598374 | 81.712412 | 60.079522 | 24.815530 | 8.903676 | +1.942171 |
| oracle_geo | 64.270187 | 83.089049 | 71.122514 | 37.583477 | 20.212597 | +9.613984 |
| oracle_rank | 69.490182 | 89.643090 | 81.661980 | 34.075908 | 13.613861 | +14.833979 |

## 配置、身份与原始评分

### saved_V08

- 配置：`{"saved_reference":true}`
- 原始评分：`runs/val/mmd-r14-codex/ledger.json` → `saved_V08`。
- 逐图预测：`runs/val/mmd-r14-codex/predictions/saved_V08.json.gz`。
- SHA256：`1e444226f3ebc854b27b7c13bd1da0232a740cf02ab8b1a67226c7014905a002`；评分退出码：0。

### V08

- 配置：`{"Y":7,"T":4,"D":4}`
- 原始评分：`runs/val/mmd-r14-codex/ledger.json` → `V08`。
- 逐图预测：`runs/val/mmd-r14-codex/predictions/V08.json.gz`。
- SHA256：`1e444226f3ebc854b27b7c13bd1da0232a740cf02ab8b1a67226c7014905a002`；评分退出码：0。

### RF_Best

- 配置：`{"B":1}`
- 原始评分：`runs/val/mmd-r14-codex/ledger.json` → `RF_Best`。
- 逐图预测：`runs/val/mmd-r14-codex/predictions/RF_Best.json.gz`。
- SHA256：`b137666e0cc4c7752c1015af0027aecdd83588c5452d01c1816f210b01e3544d`；评分退出码：0。

### RF_Final

- 配置：`{"F":1}`
- 原始评分：`runs/val/mmd-r14-codex/ledger.json` → `RF_Final`。
- 逐图预测：`runs/val/mmd-r14-codex/predictions/RF_Final.json.gz`。
- SHA256：`59a2b62d7f1b51a3221b7e14a82026a8e8cec1dc858a91a60e653dae40193003`；评分退出码：0。

### add_B4

- 配置：`{"Y":7,"T":4,"D":4,"B":4}`
- 原始评分：`runs/val/mmd-r14-codex/ledger.json` → `add_B4`。
- 逐图预测：`runs/val/mmd-r14-codex/predictions/add_B4.json.gz`。
- SHA256：`af540e30e25c422238efa9779ca3d29dc75948d16d84b2ab15c46fa5d13d86a4`；评分退出码：0。

### budget_B4

- 配置：`{"Y":3,"T":4,"D":4,"B":4}`
- 原始评分：`runs/val/mmd-r14-codex/ledger.json` → `budget_B4`。
- 逐图预测：`runs/val/mmd-r14-codex/predictions/budget_B4.json.gz`。
- SHA256：`53cc047dcdb368c08734288862668d82944e37f11e81188337b1f1c1fef0998e`；评分退出码：0。

### replace_RT_B4

- 配置：`{"Y":7,"D":4,"B":4}`
- 原始评分：`runs/val/mmd-r14-codex/ledger.json` → `replace_RT_B4`。
- 逐图预测：`runs/val/mmd-r14-codex/predictions/replace_RT_B4.json.gz`。
- SHA256：`2c4eb6a554b33d046ebeb3efc654398f85c9336501ec711e7053d3970b19c262`；评分退出码：0。

### replace_D_B4

- 配置：`{"Y":7,"T":4,"B":4}`
- 原始评分：`runs/val/mmd-r14-codex/ledger.json` → `replace_D_B4`。
- 逐图预测：`runs/val/mmd-r14-codex/predictions/replace_D_B4.json.gz`。
- SHA256：`1d3c320b0833339ec6a5f5bb9081b3668d229ea6cc280a46bd0de82874e740a2`；评分退出码：0。

### replace_Y_B7

- 配置：`{"T":4,"D":4,"B":7}`
- 原始评分：`runs/val/mmd-r14-codex/ledger.json` → `replace_Y_B7`。
- 逐图预测：`runs/val/mmd-r14-codex/predictions/replace_Y_B7.json.gz`。
- SHA256：`437fa207190a45d6bc854720aad1314991cfaee1c43b2cdee2c34b1af2ef49f1`；评分退出码：0。

### hetero_equal

- 配置：`{"T":4,"D":4,"B":4}`
- 原始评分：`runs/val/mmd-r14-codex/ledger.json` → `hetero_equal`。
- 逐图预测：`runs/val/mmd-r14-codex/predictions/hetero_equal.json.gz`。
- SHA256：`82deb7de4a933bf4920776c93210203132f9dc25dbd50a5561909abe78bcdabb`；评分退出码：0。

### budget_Final4

- 配置：`{"Y":3,"T":4,"D":4,"F":4}`
- 原始评分：`runs/val/mmd-r14-codex/ledger.json` → `budget_Final4`。
- 逐图预测：`runs/val/mmd-r14-codex/predictions/budget_Final4.json.gz`。
- SHA256：`1019f03145b92a963ea92969e9d0459e57d24e0658f5305e654ce59f344922e6`；评分退出码：0。

### budget_B2_F2

- 配置：`{"Y":3,"T":4,"D":4,"B":2,"F":2}`
- 原始评分：`runs/val/mmd-r14-codex/ledger.json` → `budget_B2_F2`。
- 逐图预测：`runs/val/mmd-r14-codex/predictions/budget_B2_F2.json.gz`。
- SHA256：`e6d54f47bdb28489c55c4170f5db5e42e494c4fbe14e7ed12edf8bd8ebf70141`；评分退出码：0。

### RF_Best_DEIM

- 配置：`{"B":4,"D":4}`
- 原始评分：`runs/val/mmd-r14-codex/ledger.json` → `RF_Best_DEIM`。
- 逐图预测：`runs/val/mmd-r14-codex/predictions/RF_Best_DEIM.json.gz`。
- SHA256：`f3644878358aa4ee7b8ad2691646304f12d750ef921bdd8a5c5e15984303d962`；评分退出码：0。

### RF_Best_RT

- 配置：`{"B":4,"T":4}`
- 原始评分：`runs/val/mmd-r14-codex/ledger.json` → `RF_Best_RT`。
- 逐图预测：`runs/val/mmd-r14-codex/predictions/RF_Best_RT.json.gz`。
- SHA256：`cc0fad07fc6cfe3a32d8d97b788882403f7cd0a2571b1ab4487728c00b54ec63`；评分退出码：0。

### RF_Best_original_order

- 配置：`{"single":"B","original_candidate_order":true}`
- 原始评分：`runs/val/mmd-r14-codex/ledger.json` → `RF_Best_original_order`。
- 逐图预测：`runs/val/mmd-r14-codex/predictions/RF_Best_original_order.json.gz`。
- SHA256：`3ecc9cb90fe1a86778d1cea50b0b42d0d4831fab9639f10004a9d60a1827f688`；评分退出码：0。

### RF_Final_original_order

- 配置：`{"single":"F","original_candidate_order":true}`
- 原始评分：`runs/val/mmd-r14-codex/ledger.json` → `RF_Final_original_order`。
- 逐图预测：`runs/val/mmd-r14-codex/predictions/RF_Final_original_order.json.gz`。
- SHA256：`5995751aa36b166630d453e0ff301a9d70f2aba8b34e2837ae75ddaeeec455c4`；评分退出码：0。

### ablate_Y

- 配置：`{"T":4,"D":4,"F":4}`
- 原始评分：`runs/val/mmd-r14-codex/ledger.json` → `ablate_Y`。
- 逐图预测：`runs/val/mmd-r14-codex/predictions/ablate_Y.json.gz`。
- SHA256：`bf4b5467ddbd89256fba5fc2ec3746a7abeda6bf2557355aa8bffd1d48f69d2c`；评分退出码：0。

### ablate_T

- 配置：`{"Y":3,"D":4,"F":4}`
- 原始评分：`runs/val/mmd-r14-codex/ledger.json` → `ablate_T`。
- 逐图预测：`runs/val/mmd-r14-codex/predictions/ablate_T.json.gz`。
- SHA256：`f1b2bb980b7f46f80f47e221c48b5745657f9e67a9a5f9405af802da356b3a61`；评分退出码：0。

### ablate_D

- 配置：`{"Y":3,"T":4,"F":4}`
- 原始评分：`runs/val/mmd-r14-codex/ledger.json` → `ablate_D`。
- 逐图预测：`runs/val/mmd-r14-codex/predictions/ablate_D.json.gz`。
- SHA256：`6251845e1008740c2cd49347eb8ea8c94a65057e23f7dd679943beb93f2387d3`；评分退出码：0。

### ablate_F

- 配置：`{"Y":3,"T":4,"D":4}`
- 原始评分：`runs/val/mmd-r14-codex/ledger.json` → `ablate_F`。
- 逐图预测：`runs/val/mmd-r14-codex/predictions/ablate_F.json.gz`。
- SHA256：`8a768501aa26db737540160ba48e63c94fbee0c165235d1f0b310028377c8f2d`；评分退出码：0。

### strong_rf_nms

- 配置：`{"Y":3,"T":4,"D":4,"F":4,"rf_nms":0.7}`
- 原始评分：`runs/val/mmd-r14-codex/ledger.json` → `strong_rf_nms`。
- 逐图预测：`runs/val/mmd-r14-codex/predictions/strong_rf_nms.json.gz`。
- SHA256：`739088b298ada5f653a1546716419d20657ad8128182fc614b005ec6aa434ff7`；评分退出码：0。

### strong_Y3views

- 配置：`{"Y":3,"T":4,"D":4,"F":4,"yolo_channels":["r0_1024","r1_1280","b2long_1024"]}`
- 原始评分：`runs/val/mmd-r14-codex/ledger.json` → `strong_Y3views`。
- 逐图预测：`runs/val/mmd-r14-codex/predictions/strong_Y3views.json.gz`。
- SHA256：`8bf0b682216d9c8b5ab48ceabed40edb7bcc4b25d198385902a3a6ff15b34d12`；评分退出码：0。

### weighted_pool_NMS

- 配置：`{"base":{"Y":3,"T":4,"D":4,"F":4},"algorithm":"pool weighted scores / max weight; class NMS .7; no averaging"}`
- 原始评分：`runs/val/mmd-r14-codex/ledger.json` → `weighted_pool_NMS`。
- 逐图预测：`runs/val/mmd-r14-codex/predictions/weighted_pool_NMS.json.gz`。
- SHA256：`c3ee8b66952f8627f5deab368f8ce9325a63442c6b5295f85383d6efba7ee00d`；评分退出码：0。

### budget_B4_NMS

- 配置：`{"Y":3,"T":4,"D":4,"B":4,"rf_nms":0.7}`
- 原始评分：`runs/val/mmd-r14-codex/ledger.json` → `budget_B4_NMS`。
- 逐图预测：`runs/val/mmd-r14-codex/predictions/budget_B4_NMS.json.gz`。
- SHA256：`d1e3d1e80afd4aa7d4ca3481210509b44d9caa5e0daf116e8e08e1a8780b2b02`；评分退出码：0。

### budget_B2_F2_NMS

- 配置：`{"Y":3,"T":4,"D":4,"B":2,"F":2,"rf_nms":0.7}`
- 原始评分：`runs/val/mmd-r14-codex/ledger.json` → `budget_B2_F2_NMS`。
- 逐图预测：`runs/val/mmd-r14-codex/predictions/budget_B2_F2_NMS.json.gz`。
- SHA256：`924dc659e527f3971f9d53c1ac65ff5b4480479938576b253f8e6ffb54349540`；评分退出码：0。

### trace

- 配置：`{"base":{"Y":3,"T":4,"D":4,"B":2,"F":2,"rf_nms":0.7},"fixed_clusters":true,"mode":"trace","GT_oracle":false}`
- 原始评分：`runs/val/mmd-r14-codex/ledger.json` → `trace`。
- 逐图预测：`runs/val/mmd-r14-codex/predictions/trace.json.gz`。
- SHA256：`a32efc931f33ddb08267198d06ba38e973c31055e95f236dedbe92cc0babfe63`；评分退出码：0。

### geo_RF_pick

- 配置：`{"base":{"Y":3,"T":4,"D":4,"B":2,"F":2,"rf_nms":0.7},"fixed_clusters":true,"mode":"geo_RF_pick","GT_oracle":false}`
- 原始评分：`runs/val/mmd-r14-codex/ledger.json` → `geo_RF_pick`。
- 逐图预测：`runs/val/mmd-r14-codex/predictions/geo_RF_pick.json.gz`。
- SHA256：`e9a8172f516edb2c9de8c91b15ca01a25b222ad13ce231462c57d50372ba457a`；评分退出码：0。

### geo_RF_half

- 配置：`{"base":{"Y":3,"T":4,"D":4,"B":2,"F":2,"rf_nms":0.7},"fixed_clusters":true,"mode":"geo_RF_half","GT_oracle":false}`
- 原始评分：`runs/val/mmd-r14-codex/ledger.json` → `geo_RF_half`。
- 逐图预测：`runs/val/mmd-r14-codex/predictions/geo_RF_half.json.gz`。
- SHA256：`a579cef4706f4f31cbccb270cfa29d7a76ec1fc926ea45b2bb087f3ac330802a`；评分退出码：0。

### geo_no_Y

- 配置：`{"base":{"Y":3,"T":4,"D":4,"B":2,"F":2,"rf_nms":0.7},"fixed_clusters":true,"mode":"geo_no_Y","GT_oracle":false}`
- 原始评分：`runs/val/mmd-r14-codex/ledger.json` → `geo_no_Y`。
- 逐图预测：`runs/val/mmd-r14-codex/predictions/geo_no_Y.json.gz`。
- SHA256：`25f92e3c8acc3a80fa843d67c1cb181b584a03635db26386a94bce95d4686117`；评分退出码：0。

### geo_medoid

- 配置：`{"base":{"Y":3,"T":4,"D":4,"B":2,"F":2,"rf_nms":0.7},"fixed_clusters":true,"mode":"geo_medoid","GT_oracle":false}`
- 原始评分：`runs/val/mmd-r14-codex/ledger.json` → `geo_medoid`。
- 逐图预测：`runs/val/mmd-r14-codex/predictions/geo_medoid.json.gz`。
- SHA256：`569203ce2a0d61062d8c456931b1bf5b0364c06d2147add98dff2f41526c7aec`；评分退出码：0。

### score_unique_model

- 配置：`{"base":{"Y":3,"T":4,"D":4,"B":2,"F":2,"rf_nms":0.7},"fixed_clusters":true,"mode":"score_unique_model","GT_oracle":false}`
- 原始评分：`runs/val/mmd-r14-codex/ledger.json` → `score_unique_model`。
- 逐图预测：`runs/val/mmd-r14-codex/predictions/score_unique_model.json.gz`。
- SHA256：`c21c1e43e5388224bcd05831378494533a9f7003150e593130e43f8eb7cea329`；评分退出码：0。

### score_agreement

- 配置：`{"base":{"Y":3,"T":4,"D":4,"B":2,"F":2,"rf_nms":0.7},"fixed_clusters":true,"mode":"score_agreement","GT_oracle":false}`
- 原始评分：`runs/val/mmd-r14-codex/ledger.json` → `score_agreement`。
- 逐图预测：`runs/val/mmd-r14-codex/predictions/score_agreement.json.gz`。
- SHA256：`5237e370712b5782f8f351d79d3393684a9bf57523c6e0550054e9d3354b9076`；评分退出码：0。

### oracle_geo

- 配置：`{"base":{"Y":3,"T":4,"D":4,"B":2,"F":2,"rf_nms":0.7},"fixed_clusters":true,"mode":"oracle_geo","GT_oracle":true}`
- 原始评分：`runs/val/mmd-r14-codex/ledger.json` → `oracle_geo`。
- 逐图预测：`runs/val/mmd-r14-codex/predictions/oracle_geo.json.gz`。
- SHA256：`afe904a05a448ceb0cb4361435fb564be4c76f995fcee3633e46d76e5d38919f`；评分退出码：0。

### oracle_rank

- 配置：`{"base":{"Y":3,"T":4,"D":4,"B":2,"F":2,"rf_nms":0.7},"fixed_clusters":true,"mode":"oracle_rank","GT_oracle":true}`
- 原始评分：`runs/val/mmd-r14-codex/ledger.json` → `oracle_rank`。
- 逐图预测：`runs/val/mmd-r14-codex/predictions/oracle_rank.json.gz`。
- SHA256：`e0c77d108c2588aae3b5101a34d070fa37a30cbe6f8f6a784280da5310953d4a`；评分退出码：0。

