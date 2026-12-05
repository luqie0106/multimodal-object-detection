# R45 NVMe 输出切换授权（待用户执行）

## 当前状态

78项存储校验、1614→1616两步恢复与检查点写后双路径校验全部通过。
当前安全暂停于1616，未启动正式训练。用户已执行v3授权脚本：NVMe受控挂载、
固定文件复制校验及systemd配置发布完成；训练用户NTFS验收退出1，未启动正式训练。
实际`/mnt/mmdtraining`被NTFS呈现为`root:root 0700`，luqie不可遍历。
局部修复脚本[`fix_nvme_output_owner.sh`](../research/r45/fix_nvme_output_owner.sh)
只调整本次新建输出目录、26份复制文件和两份新验收日志的所有权/权限；先核对
原错误日志确为该路径PermissionError，其他错误立即退出。用户执行后重新运行原验收，
通过才启动训练。未经用户执行不得修正权限；原始资产没有删除或更改。

## 完整脚本与执行

完整源码：[authorize_nvme_resume.sh](../research/r45/authorize_nvme_resume.sh)。
Ubuntu审核源码：`/home/luqie/projects/mmd/research/r45/authorize_nvme_resume.sh`。
最终授权快照：`/root/mmd-r45-reviewed-v3/authorize_nvme_resume.sh`，由以下用户命令建立。

```bash
# 预览，不修改挂载、配置或训练文件
bash /home/luqie/projects/mmd/research/r45/authorize_nvme_resume.sh --dry-run

# 审核后封存：只复制脚本、校验固定SHA并dry-run，不执行挂载或训练
sudo /bin/bash --noprofile --norc -c '
set -euo pipefail
export PATH=/usr/sbin:/usr/bin:/sbin:/bin
umask 077
d=/root/mmd-r45-reviewed-v3
test ! -e "$d" && test ! -L "$d"
install -d -o root -g root -m 0700 "$d"
install -o root -g root -m 0500 /home/luqie/projects/mmd/research/r45/authorize_nvme_resume.sh "$d/authorize_nvme_resume.sh"
printf "%s  %s\n" 52c6a77be4e11b3df9af751e59f3494ca33c7f13eeb09851d21deb26d81a2fea "$d/authorize_nvme_resume.sh" > "$d/SHA256SUMS"
chmod 0400 "$d/SHA256SUMS"
sha256sum --check --strict "$d/SHA256SUMS"
/bin/bash "$d/authorize_nvme_resume.sh" --dry-run
'

# 上一步成功后执行root专属快照；配置验收通过即自动开始正式续训
sudo /bin/bash --noprofile --norc -c '
set -euo pipefail
/usr/bin/sha256sum --check --strict /root/mmd-r45-reviewed-v3/SHA256SUMS
exec /bin/bash /root/mmd-r45-reviewed-v3/authorize_nvme_resume.sh --apply
'
```

当前脚本SHA-256：`52c6a77be4e11b3df9af751e59f3494ca33c7f13eeb09851d21deb26d81a2fea`。
本次仅将root日志目录改为`/root/mmd-r45-nvme-logs`；原权限检查保持不变。
已核实`/var/log`为`root:syslog 0775`，未修改其权限。新版语法检查及普通用户dry-run通过。
语法、4项权限边界回归测试、Ubuntu内嵌SHA/O_DIRECT实读、拒绝用户可写执行路径、
dry-run及生成的systemd单元静态校验已通过。root快照尚未建立，须由用户亲自执行上面的命令。
NTFS实盘写入/隔离验收尚未运行，必须在用户授权挂载之后执行；任何失败不会启动训练。

### 权限边界修正

- root主流程仅使用内嵌纯读取SHA/O_DIRECT函数；`/usr/bin/python3 -I -S -B`
  排除PYTHONPATH、当前目录、用户site及site初始化代码。不把项目加入root解释器搜索路径。
- `storage_recopy.py`补入固定源码SHA清单；其项目导入仅发生在systemd `User=luqie`
  的文件系统验收进程，且在导入前明确断言UID=1000。
- root执行前检查脚本及所有父目录：必须root所有、无组/其他用户写权限且不是符号链接。
- 26项复制清单直接内嵌在上述SHA覆盖的脚本中，不读取普通用户可修改的外部执行清单。
- root快照目录0700、脚本0500、SHA256SUMS0400；普通用户无法修改或替换。
- root执行日志移至受保护的`/root/mmd-r45-nvme-logs/`，不向用户可替换的
  项目日志路径写root回执。runner使用同一次读取并验证SHA的字节生成副本。

## 授权操作

1. 确认没有R45/准入/归档任务运行，源树仍为已验证1616；检查冻结脚本SHA与固定文件清单。
2. 停止现有Windows只读automount，正常卸载；不使用强制卸载。
3. 对UUID `460EC9430EC92D2D`执行离线`ntfs-3g.probe --readwrite`、`ntfsinfo -m`，
   拒绝异常/休眠卷，不使用force、remove_hiberfile、ntfsfix或Windows修复命令。
4. 建立root专属0700目录`/mnt/mmdprivate`，在其下将NTFS挂载为rw。
5. `/mnt/windows`使用只读bind view，继续只读访问Windows系统目录和已有项目资产。
6. 仅新建`C:\MMD-Linux-Training`，bind到`/mnt/mmdtraining`，
   输出目录为`/mnt/mmdtraining/r45-large-1616-01`。
7. 从SSD隔离运行树复制**固定26文件、9,208,399,095字节（8.576GiB）**。
   逐文件校验复制源流SHA、目标普通/O_DIRECT SHA和源身份；任何差异立即退出。
   文件绝对路径、大小和SHA均嵌入脚本，dry-run在`plan.json`逐项展开。
8. 创建下列全新systemd单元及`/etc/mmd-r45-nvme/`配置。存在同名文件即拒绝覆盖。
   保留`/etc/fstab`原文，通过原生`mnt-windows.mount`覆盖其自动生成单元；
   原automount在后续访问时仍可触发受控挂载。
9. 以与训练相同的systemd沙箱执行64MiB NTFS测试：原子替换、旧打开句柄视图、文件/目录
   fsync、普通/O_DIRECT一致性，以及Windows/源码只读、私有挂载不可访问、输出目录可写。
   测试文件仅为本次新建文件，保留在输出内，未删除已有资产。
10. 验收通过后启动`mmd-r45-nvme.service`。从NVMe复制的1616 Last继续，
    原算法、Best/Last策略与检查点保存周期保持不变；继续使用已有写后完整性检查。

### 新系统配置文件

```text
/etc/systemd/system/mmd-nvme-guard.service
/etc/systemd/system/mnt-mmdprivate-windows.mount
/etc/systemd/system/mnt-windows.mount
/etc/systemd/system/mnt-mmdtraining.mount
/etc/systemd/system/mmd-r45-nvme-check.service
/etc/systemd/system/mmd-r45-nvme.service
/etc/mmd-r45-nvme/check-ntfs.sh
/etc/mmd-r45-nvme/check-output.py
/etc/mmd-r45-nvme/check-ready.py
/etc/mmd-r45-nvme/run.sh
```

训练服务使用luqie（非root）、ProtectSystem=strict、ProtectHome=read-only、
只允许专用RUN目录写入；`/tmp`与`/var/tmp`映射到其NVMe tmp目录，缓存也指向NVMe。
私有Windows底层挂载和机械盘桌面挂载对训练不可见。设备路径使用UUID。
系统、依赖、源码、数据集及预训练初始化权重继续位于870 EVO；现有冻结评分入口不改。
原runner仅在独立`/etc`副本固定源码根路径并使用NVMe缓存路径。

## 容量与删除清单

- NVMe当前可用34,364,256,256字节，复制后预计25,155,857,161字节（23.43GiB），
  再减去64MiB验收文件和小量日志。
- 启动前保留至少12GiB空闲门槛，供既有Best/Last保存协议使用。
- **待删除文件：0。预计释放空间：0。** 不移动/覆盖原1616树，不修改可信Windows原件。
- 历史YOLO归档不包含在此脚本、不启动后台复制，不阻塞正式训练。
- NVMe26项复制和NTFS写入验收等待用户执行；没有把dry-run写成已完成迁移。

## 回执与恢复边界

root预览/执行日志：`/root/mmd-r45-nvme-logs/<时间-PID>/`。
普通用户源码dry-run日志仍在
`/home/luqie/projects/mmd/runs/ops/r45-linux-migration/nvme-authorization/<时间-PID>/`。
包含stdout/stderr、退出码、逐项计划、复制SHA、失败阶段/堆栈和成功回执。
发生中途失败时保留新输出证据；不盲目重跑、不清理、不自动删除已创建文件。

训练日志：`/mnt/mmdtraining/r45-large-1616-01/logs/`。

```bash
systemctl status mmd-r45-nvme.service --no-pager
```

本次会直接启动服务，SSH断开后继续运行；未额外设置开机自动训练。
