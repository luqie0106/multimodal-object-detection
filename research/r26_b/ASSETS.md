# R26-B 证据与资产索引

2026-12-16。以下跨分支引用采用 `git show <提交>:<路径>`，无需把实现合入本分支。天选根目录为 `~/projects/mmd/`。本次只比对 Git 对象、源码、历史汇总、文件元数据与科研文件摘要。未反序列化权重或预测，未重新计算任何模型输出、标签或评测。生产分区只取文件身份、代码及回执字段，未对测试预测或 ZIP 重新开包或计算内容摘要。

## 一、查证入口

|工作|协议、执行与归档入口（相对仓库根）|审计要点|
|---|---|---|
|上游| `29baa92:research/r20_lgf/{assets,single,clusters}.py`、`evidence/assets.json`，`c83ac6e:research/r21_fusion_design/{a0.py,RESULT.md}`|候选、图序、折、簇与 assign/group_data|
|R22 校准与 R| `f9fa1abc5fbb7c88d26cd43f66b79c57867ca92c:research/kiro/r22/PROTOCOL.md`，`195952e3f61ed0cb494eeaebefe303fbd0b9c0cb:research/r22_kiro/` 的 FREEZE、r22.py、rank.py、evidence/{report,rank,verdict}.json|合成投影和真实留折信用分开|
|H1 / H2| `adaae589bba3fa5e8340bdb7a2a5351f8530cd38`、`a9bd8edddbdc98404752aa3ff804fdfcc8e4ba6b` 的 `research/r22_kiro/h1`、`h2`，PROTOCOL、RESULT、transfer.py、contract.py、export.py、score.py、evidence/{heads,result,export}.json（按阶段）|执行 3bff2c1 / 41c3add，后者恢复导入环境，同一头|
|H3| `2beed001400ae1dc727f8642da54aa8626f23aef:research/r22_kiro/h3_screen/` 的 PROTOCOL、RECOVERY、RESOURCE_UPDATE、run.py、pressure.py、RESULT、evidence/{admission,primary,pressure/pressure}.json|主评 93a6d0a。压力成功版本 022b6e2，见报告。生产另见 `7788fc0ea4f34291d451f988242d392c4bca64a0:research/r22_kiro/h3_realhs/` 的 PROTOCOL、pack.py、RESULT 与 evidence/complete.json|
|R24-A| `91ef8ea` 协议，`15d06dcbac5987a565ca458df70e59d40fd696bc:research/r24_a/` 的 PROTOCOL、capture.py、replay.py、RESULT、evidence/{capture,S0,QB}.json|外部请求与普通 query 分离|
|R24-B| `bf82e4afb34a497602c078faf22f403a3c24d9e4:research/kiro/r24/PROTOCOL.md`，`0ecce69aa406fd46f9c8831a08e1f2bd1d3be0e9:research/r24_b/` 的 FREEZE、a.py、b.py、ledger.py、RESULT、TABLES、evidence/{a,b,inputs}.json|K1-b 的 reference 返回截断前已信用排序行及原分、簇成员追踪|
|R25-A| `c8a8633c1524fa77b2533b7abc0b02bdf5bb12e0:research/r25_a/PROTOCOL.md`，同目录 A0.py、B0.py 与 RESULT、evidence/{A0,B0}.json 在 `c49371e9ab1f6d59b7f77b8da6647a7974f4485f`，B1.py、B1_RESULT、evidence/b1/B1.json 在 `e957c808aa699e14d630b5aa1d9d888069060e9e`|B0/B1 实现 78afadb / 9e0a19e。C0 另见 `310047581c6911d52f0bafc74fe21fa0d6ba8ee9` 的 C0_capture.py、C0_score.py、C0_RESULT 与 evidence/c0/C0.json|
|B1-T| `d952da4c0e42a104e7d2b5d8f9c282369da31281:research/r25_a/B1_TRANSFER_PROPOSAL.md`，`fcb74a77930b04f991522c6c1bc07583f2d3de21:research/r25_a/transfer/` 的 b1_transfer.py、capture.py、run.sh、RESULT、evidence/{heads,h_parents,capture,scores_locked,result,resources}.json|执行 a30238b，五头在 H 之前锁定，预测文件在 H 标签评分前锁定|
|R25-B| `e7fb46572f3d0335305d24eda8da0fd090ec61fc:research/r25_b/` 的 PROTOCOL（来源 a33ee85）、FREEZE、capture.py、shared.py、mh0.py、mh1.py、RESULT、TABLES、evidence/{capture,mh0,mh1}.json|原生 FDR、备用框对照与边界|
|旧信用、评分| `f6289452a72cd1396afdca45afb356f7be72dc63` 的 r31_astra.py、r31_astra_config.json、r38_r39_credit.py、mmd_r38_r39_v16.json、e05_competition_eval.py，另见 `2beed00:research/{e0_round18/e0,r44_production/fusion}.py`|R31 build/target/study，V38 TransferExpanded，真实源及场景折。历史 E0 实际部署文件由 H3 绑定 SHA256 ed250d31566f987b7547abc25341c4004bf129c453a1a9ed5a53ae2cfa37f5ae|

## 二、允许的科研域

以下是本次天选单线程流式 SHA256 身份核验值，文件路径相对项目根。S1–S4 的引用以本表为准。只核内容摘要，未打开标签查阅个体。B 的 COCO 标注按 R20 single.annotation 转原图归一化 cxcywh。H 的正式评分用 V16 truth 和 manifest 图序，不能用另一份 COCO 文件自行改序。

```text
69f8802e854f4fb58b7cc062e6b04bbb57aa93d2f27dcb5d9896e55c9f661665  runs/research/c3r-20261214a/A.json
3a5e334c61ebf374c2dd00e3213503171b71564f71c5ac66ea538074ce12a34a  runs/research/c3r-20261214a/B.json
2f81b0167c74afae5fb2ae193dafdd32b49ffa26d9dcd754158fdb5207e9deb2  runs/val/mmd-r4a-scene-reviewed.json
33f02e7fda123f0ea4df6e5d5cf1ca839429de9e3d516c85262a37b1613db36a  runs/research/c3r-20261214a/hgroups.json
eff91a912bd953f812860ab6747b2c83f575b08ac9cb68e9f9a83ef32db771aa  .e02-split/multimodal_val_30.txt
3594c504c0e639baf0ffa68aa3a1f0462392aa50733d4341759e8c129a2cc42d  runs/val/mmd-r9b/joint-v1/truth.json.gz
28af2194e8ac9171b8c2eac0cbd2aeb5442cb3280ea3662f7a4ea9656bf74188  runs/val/mmd-r9b/joint-v1/dimensions.json
b05532eab1779ced64328d93be1d1024fae4b9011a5d1b438b549a51e05d9e5f  docs/evidence/r31_astra/split.json
```

三族 A 端点按 F/R/D 为 ECDet-X 50、RF Medium 50、DEIMv2-X 100。权重身份按 `3b25003:research/r25_a/transfer/production/contract.py` 的 ENDPOINTS，依次为 `4d6a247891b5fdbb8d9916d27ef0c31b3bbe1e0b75b3602d25ef62cd5f495748`、`debae63b7ca21c4446818547ad22c0ec1416c63d9d2eefeb9bb5d59d4bdc43e0`、`00659103c74f26b7fcf16f10e2eb4400d18f80350c67ce6c5664a345d13866a6`。这是历史绑定，本轮无需加载或重验检测权重。A 的自身预测为训练内，禁止拼入 B 留折样本。

```text
3dfb41a913a1af941883112e6b0614a759f41bdd54c7e3cad455ad14cb11ee63  runs/research/r19-lf-e0-20261215a/inputs/A.json
75abddeb667e48ec0f2065b59aae091b17f530c2e5cbe535092d7d3c433f0ddc  runs/research/r19-lf-e0-20261215a/inputs/B.json
2e76ec8d3921dbb2cc74e712e51bd972d8898f2de7ff2db27113c52bd7e10db8  runs/research/c3r-20261214a/fa/final_export/final_ema_h600_raw_top300.json
3cb9782a38582d53d7c05aa5d031a4ed5522193c6d964e8773225b868c7b7598  runs/research/r20-lgf-20261215a/R/A.json.gz
a302bed6aabf1ddbc8f37e049430acd7bcfe398435ab6129f07fc2177f4c84c7  runs/research/r20-lgf-20261215a/R/B.json.gz
e5393a451501aaacf4acf4ce30b30754190a8c8c2c09f607d45ac4356b4f37e8  runs/research/r20-lgf-20261215a/R/H.json.gz
9aabad50e3f3d1143656a8cb4cc65b4af9d8eb670bf5013918514154fe637426  runs/research/r20-lgf-20261215a/D/A.json.gz
51e15e9dd2259de5e5b1b3ad8bacc86d9e7fd43e44a0dd38436a89a252db9cb0  runs/research/r20-lgf-20261215a/D/B.json.gz
ca7418ee8d1c2e59c4a8dfb9e50c19525ac8f9ce0b1c7702b7364ce8445f76df  runs/research/r20-lgf-20261215a/D/H.json.gz
20b26519651ab5bd6e1b42806668707ac4bfa74b3da46812b956e15fb4aabdb3  runs/research/r20-lgf-20261215a/D/B-edge.pt
f7c02ddf53ba7a84d5b82159246d861bc5791e3c2a906a8fbe720c641094663c  runs/research/r20-lgf-20261215a/D/H-edge.pt
ce201580dae3ba6c176811f4306c4f6ba2fb4e6d74d5b40ba21dcc9121e19dc0  runs/research/ecdet_x_migration_20261209/formal-final-20261209a/final_export/final_ema_h600_raw_top300.json
afc2e94e017b341907d0b561b46605389bbadae357856c92a29abfc5b83af895  runs/val/mmd-r12-rf-native/job-20261128-210723/result/candidates.json.gz
130487c7593187563636cb9f7ebc6505fad82c10c9a620e40c8d42c2631e57b3  runs/ops/r28-jobs/mmd-r28-x-1024-cpu3/managed/final/candidates.json.gz
```

以下为各阶段首选复用对象。H3 投影不能当作真实接口。K1 的成员账本用于回溯原分，不把近邻框当作同一行。

```text
2e28be36cf5232b56aa71db5bd800de6e9471bc86e130591a0286d591c5cab60  runs/research/r22-kiro-20261215/features.npy
1138b6ca833474409d5caeedd767666436280b1978a738bc3fc8174873348e5f  runs/research/r22-r-h1-20261215/heads.joblib
25eaef4cf48e2e689810a4922312905dbd8aa1a62bb7dd9bb7dea6da03ca34c9  runs/research/r22-r-h1-20261215/scores.npz
67fed542aa220ef7ee0524a3f39e70f55be4268a9b07d408d1eadd1efa906bd2  runs/research/r22-r-h2-20261215/scores.npz
cf96d1c6742c1e2a70522d7fe8aad1ffd708bf6f3d4cfe54a8b74fb29252b47b  runs/research/r22-r-h2-20261215/XFinal-H-edge.pt
fb3666d928812f9f0ad4d05b6855e2f3d830dd3fe5847c1c884e032af231302a  runs/research/r24-a-20261215/parents.npz
d94642375116d59b54a6877a9196e2d1f72d47b8e17555f586ce6ac991d8a347  runs/research/r24-a-20261215/requests.npz
8bc413774dd1959997465103a550e56619dc1f340f6a1c1da28563fb16468884  runs/research/r24-b-k1-20261215/traces.pkl
fc88e8a49c6ce3b41ea725a8a453f8d423f84f816babfd763a6b53c12d7986b1  runs/ops/ecdet-closeout-fusion-20261210/results/V38-dual44-control-ECDet2/predictions.json.gz
37837121787edcaf13646ec46f9bb72156380fe2f682ed8facc5a2f292da4be3  runs/research/r25-a-20261215/B0_oof.npz
46d8f1f67705a364913e754efadc761948c7f705b4730233f61705e39068ad64  runs/research/r25-a-b1-20261215/B1_oof.npz
7b2433f9d1297b3821fd021249439abdd44a8cf6f7f8260c46d0272c480b227c  runs/research/r25-a-b1t-20261215/heads.joblib
eac89ec7663a22f52165b705cecfb51dea4e5680aa610a586e42b0839b0fa7d0  runs/research/r25-a-b1t-20261215/h_parents.npz
ccffa1a979aeb06d62d52fb987720b2a3730c0533bbc70ec14c7fb04d35b406f  runs/research/r25-a-b1t-20261215/h_requests.npz
42de9f0a82abeb7cd556b34b18fd6299d7a3ccd96ff4bdc7f434774a5ddd1410  runs/research/r25-a-b1t-20261215/scores_locked.npz
2ec3187e93e60dc80f1b5a9f586aec4c314714e7b600a6cc0531950ead0220ea  runs/research/r25-b-mh-20261215/fdr.npz
```

### 实际保存边界

- B 的键为 (stem, W0 原序 0…99)，由 parents 的 cls、boxes、confidence、dims 锚定。B0 有 X、E、Y、fold、noF、pred=[X,Xh]，B1 有同折 Q、utility、scores、within_class_rank。score 顺序 W0/M/N/D/R22，utility 从 M 开始少 W0 列。W0 原分用原精度，不能从 float32 X 反造。R22 的 features.npy 仅前 25 列，其余在 B0 X 内。B1 已复建 R22 留折分，不再拟合。未见可复用的 B1 五折头权重。
- H1/H2 分数文件有 image、box、category、W0、monotone、R22-R，行在各自池内按图保序。49 列是运行时生成，已归档分位数和输入，不声称保存了两个逐行矩阵。H3 主目录有 primary.json 与压力汇总，未见独立逐行投影分数和关联表。不能由总覆盖数反推哪些行改动。
- H 的键为 (stem, REF 原席序)，用 offsets 展开。K1 `traces[stem][0][:100]` 保存 (终框, raw)，[1] 是簇/补框追踪。h_parents 已有 old、raw、credit、v、p、cls；h_requests 有 q、hidden、parent_sha。scores_locked 的 score 顺序 REF/M/N/D/V-only，utility 无 REF，未单存每个 E 与 Q 分量。仅用乘积不能反解二者。
- B1.evaluate 与 B1-T.score 的逐阈匹配矩阵在内存中，汇总保存事件，B1_oof 与 scores_locked 的写出字段没有逐行 GT ID。B0 的 Y 平均值也无法反演十个位。若另批，先复用任何经身份核实的同义逐行账本，否则仅从已锁行和原标签补做缺失的匹配归账，不重建检测器、WBF 或历史全流程。B 的 GT 序号在图类内，H 的原实现用图内全类序号，统一转成 (stem, 类, 该类原标注序号)。不得跨域连接同名序号。
- fdr.npz 是 700×300 原生 FP32 查询，含 query、top_flat、corners[4,33]、ref、hidden、logits、boxes、native、project 等。mh1.gather 按同次 flat//12 和 flat%12 关联，随后才用同类 IoU 将普通查询映到 W0。与外部请求、D 的八列 sidecar 均不同。首批无需加载。

## 三、永久保留，科研禁用

天选 `~/projects/mmd/runs/production/r25-a-b1t-realhs-20261215/` 整目录列为永久留存，包括原回执、失败状态、行来源与下表。此为保留索引，未更改权限、备份策略或移动文件。保留原 61.7 包和 R22 包。无任何科研阶段引用此区作输入。

生产档案目录为 `research/r25_a/transfer/production/`。准入停机 `6f2569578092fd477bb1a4132c0672cb34e76d15` 的 RESULT 和 admission.json 仍有效。其两个子提交分工不同。实现为 `3b2500357f117fb9c2766d0c842bd46413c75aa6`，核收为 `6c8dc35c8cce9fc2d7f9d3c062ee8f0e36a81211` 的 RECOVERY、final/verification.json、attempt.exit、gpu.exit。天选 anchor、F、R、D 回执 source 均为前者，部署 contract.py、pack_locked.py、supplement.py 与前者逐文件摘要一致。

|相对生产目录|已留存字节|回执 SHA256|
|---|---:|---|
|F-native.json.gz|6,873,070|`4825e837865d1178d66e4bf5888f77af35362a09541b732ee97562c5863c57cd`|
|R-native.json.gz|6,419,340|`44137273e8f65569e603e5dc4fe6c63d309c8f60d16cf6a422bd7acb6c957a0b`|
|D-native.json.gz|8,237,004|`a5e4c945d7178ad74947debd91a58986f64b1598f361d1d04cf34ce2d6f7f98a`|
|s0_parents.npz|7,437,150|`2c20b887e619d136d61bab3de2209ca9749e35beb0f6576d3ea2a240335fe72d`（anchor）|
|f_parent_requests.npz|104,100,704|`40c09ef55e7befa1d1ef71439fac90e12c51583ef6cd61830753967706f68e3f`（F）|
|score_lineage.npz|5,821,818|已见文件及独立逐行通过回执，核收 JSON 未列该文件摘要|
|delivery/results.zip|2,505,319|`8f98425a92a88a97b4ba0c4cceaa006c48386196d7c3570559dc7b331509f5ec`|

同一锚点 ZIP `4c40c712141d2b979ea98515d959c297d7e3f609cf71314f42cab1250ec5473a`。R22 平行单包 `3f18d8a0bca436f10e7c3ffb3a3b3611356eb3ca9076be6bc7f37c9559e28fec`。线上分数来自负责人结案，不在核收提交中。
