# 2026-12-17 · H600 成熟双池后端复核

1. [双池主结果](BACKEND.md)：ECDet 与 IRX 第二旁路、B1-T V-only、R24 固定原生几何对照及 HG1 备用框。
2. [P13E2 真实后端补验及可执行性](ADDENDUM.md)：同套 B1-T 四头封存分数穿过 RGB SAM33、Agree20 与 HS，原生产 IRX 仅核对回执，不执行。
3. [合计实耗](resources-all.json) · [本轮证据清单](assets-all.sha256) · [36 份历史回执指纹](history.json)。

各池都使用同一 H600，不是独立验证。IRX S0 与 RGB HS 不能合并。*.json 原配对区间和折数均为描述项。未重启任何 GPU 服务，未修改生产资产；三族生产导出摘要源于历史身份回执，不是重新验包。

原始日志、time、封存数据和大件留在天选 runs/research/mature-backend-20261217a，仓库仅收录清单、脚本和小型摘要。go.sh 指向原运行目录及历史环境，不应从仓库目录直接执行，也不要覆写原有结果。hedges.py 与 rgbhs.py 为核对字段时停止的入口；hg.py 和 rgbhs2.py 是相应有效入口。
