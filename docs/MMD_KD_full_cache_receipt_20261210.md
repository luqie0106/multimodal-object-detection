# KD 全量教师缓存回执（2026-12-10）

状态：**缓存生成完成；覆盖率审计未完成（被读取层退化框策略阻塞）；正式 KD 训练未启动。**

## 身份
- 源码：`c4e37917af9ba46855d75269ae709a1ba8169882`（分支 `research/heterogeneous-kd-20261209`），部署 `…/heterogeneous-kd-20261210/deploy-c4e3791`（`SHA256SUMS` 逐文件核验通过，0 失败）。
- 运行目录：`/home/luqie/projects/mmd/runs/ops/heterogeneous-kd-20261210/full-cache-c4e3791`，systemd 单元 `mmd-kd-full-cache-c4e3791`，服务峰值内存 3.78 GiB（MemoryMax 4G），GPU 持共享锁。
- 准入链（均为 CPU，通过）：response-boundary（旧运行）、cache-contract（3 项）、ema-bn（合成多步 + 恢复）、native-fresh=75、native-resume=0、C4/ECDet 单图生成器探针 0（`offline-cpu-cb6fd8c`）。

## 缓存
| 教师 | 状态 | 图像 | 分片 | manifest sha256 | GPU 峰值保留 | 前向墙钟 | 总墙钟 |
|---|---|---|---|---|---|---|---|
| C4 | complete | 1400 | 88 | `8393077b…7628a7` | 766 MiB | 176 s | 246 s |
| ECDet | complete | 1400 | 88 | `44a0acbf…b3f7e7` | 530 MiB | 311 s | 375 s |

C4：Final100 EMA（`ce9127da…`）；ECDet：固定 Final50 EMA，无 Best 重载。缓存存原始原生响应，未做任何框裁剪或修复。

## 审计阻塞（未解决）
`audit_cache` 经 `TeacherCache.get` → `_cxcywh_to_clipped_xyxy`，遇到裁剪后退化框即抛 `ValueError`，审计在第一个此类图像终止，**没有生成覆盖率**。

全缓存只读扫描（`receipts/degenerate_box_scan_full_cache_c4e3791.json`）：
| 教师 | 行数 | w/h≤0 | 裁剪后退化 | 含退化行的图像 | 退化行最大分数 |
|---|---|---|---|---|---|
| C4 | 420000 | 70 | 179 | 106 / 1400 | 0.189（≥0.3 为 0，≥0.1 为 1 行） |
| ECDet | 420000 | 38 | 38 | 25 / 1400 | 0.0098 |

## 本轮失败/修复链（均保留回执）
f5f93e5 缺失 `rpsb_batch2_admission.py` 与 test_cache 提前求值 → 99a7f14 EMA BN 位级检查与原生 EMA 不兼容（方案 A 修复，b6eaca2/d185ff5）→ d8ee32d C4 源码文件集 → cb6fd8c 框 [0,1] 检查 → ee4cb4b/f623a2c GPU 预检含自身 PID / 缺 shim → dd30f1c 写入侧 w/h>0 检查（c4e3791 移除）。
