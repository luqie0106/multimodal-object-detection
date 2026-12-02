# V12 H600 初始缺失资产与同步记录

**2026-12-02 更新：用户已完成同步，601个文件、40,181,290字节均通过大小/SHA核验；V12基准及三项迁移已完成。以下清单保留生成时的缺失快照，`present=false`不代表当前仍缺失。当前结果见研究报告§10与`migration_input_verification.json`。**

来源：既有 R29 `execution_manifest.json`，本地保存于 `runs/research/mmd-r29b-astra/windows-evidence/external/mmd-r29-astra-execution_manifest.json`。本清单是封存时的精确大小与 SHA，不冒称本次 Windows 实时 stat。只读 SSH 元数据查询被本机网络权限阻止；没有运行 Windows 工作负载。

V12 需要用 `NMS.70(原始整图 W + NMS.70(四窗 accepted))` 替换 W，再按原 16 源、总权重 15.5、WBF .75、top100 重组。Mac 已有原始 W、其余 15 源、GT、场景映射、冻结配方及 plan；缺的是四窗 H600 原始缓存。

| 缺失内容 | Windows 根目录下相对路径 | 数量 | 字节 |
|---|---|---:|---:|
| H600 四窗原始分片 | `inference/<stem>.json.gz` | 600 | 39,773,863 |
| 索引与身份链 | `inference/index.json` | 1 | 407,427 |
| 合计 | | 601 | 40,181,290（38.32 MiB） |

Windows 根目录：`C:/Users/96451/projects/mmd/runs/research/mmd-r29-astra/`。

Mac 目标根目录：`/Users/hualaiwu/Documents/mmd/runs/research/mmd-r29-astra/`。

逐文件精确源路径、目标路径、大小及 SHA：`v12_missing_assets.csv`；完整身份：`v12_missing_assets.json`。没有要求任何模型权重、图像、Test1000 文件或新的推理。

- index SHA：`e72989095f13f7d244120d2efa2d537aeca658cae4b648fa08e3908cad9073b3`。
- 原亲本 checkpoint SHA：`9c07f225367b47120a10c93e588d62f496ebe439d42cd519a017e26293c71eb3`（Best87 EMA）。
- R29 protocol SHA：`8af7bb2f37e625681ed01fc88ba375d30e5fc6f095b7fd1a49a4d60647ab0df7`。
- V12 冻结配方 SHA：`9bfd782311d55cc09eb8d50fb03932551439b742cc005682567198de281ef294`。
- 重组后 H600 目标：`0.5855073752058932`，不是用 V10 分数加差值估算。

在 Mac 终端运行：

```bash
mkdir -p "$HOME/Documents/mmd/runs/research/mmd-r29-astra"
scp -r \
  'tianxuan:C:/Users/96451/projects/mmd/runs/research/mmd-r29-astra/inference' \
  "$HOME/Documents/mmd/runs/research/mmd-r29-astra/"
```

或运行本目录 `pull_v12.sh`，它只做 SCP 和本地标准库 SHA 验证。研究副本内 `runs/research/r29-readonly` 指向该 Mac 目录，文件到齐后会立即可见。同步后只执行 `run.py migrate` 中的有限候选迁移，不重做全部 V10 探索。

若 Windows 已保留 `supplement/pretop/FullLocal-A.json.gz`，单独该完整 pretop bank 可以进一步减少传输；当前没有它的封存大小/完整身份链，故本次可直接核验的同步方案采用上述 601 个已有文件。不要用 `predictions/FullLocal-A.json.gz` 的 top100 文件代替。
