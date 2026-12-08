# R45 AMD IOMMU有界对照（2026-12-05）

## 结论

默认Translated域在`7.0.0-30-generic`的同13资产校验已失败。
随后用户经GRUB编辑单次启动同一内核，仅追加`iommu=pt`；实机确认控制器IOMMU域
变为identity，Secure Boot仍开启。**本轮校验工具系统Python导入即崩溃，随后发现
解释器文件buffered/O_DIRECT读取SHA不一致，已停止。原13资产三轮校验尚未启动。**
不能把本轮描述为完整协议通过或断言定位了AMD官方报告的同一个Bug。
未清理页缓存、安装驱动、修改永久GRUB配置或启动训练。

## 用户提供的上游证据

1. [Launchpad 2166838](https://bugs.launchpad.net/bugs/2166838)：
   AMD平台64位DMA存储损坏SRU；Ubuntu记录7.0.0-42.42验证通过。
2. [SATA回归报告及AMD回复](https://lore-kernel.gnuweeb.org/regressions/178793532947.1861819.4688629821762072134%40gmail.com/T/)：
   报告机器为Ryzen 8700G、原生AHCI控制器1022:43f6，Translated/DMA-FQ失败，
   iommu=pt长期读取未复现；AMD回复提醒可能不是同一个问题。
3. [AMD补丁系列](https://lore-kernel.gnuweeb.org/all/20260908190600.226485-1-mario.limonciello%40amd.com/T/)：
   root-port enhanced atomics可能误处理64位IOVA的高位；补丁针对NBIO7.7/7.11，
   包含Phoenix/Hawk Point主桥1022:14e8。主线提交
   `4fde448225123442c5796f54b7a4400e2d3cbaf6`。
4. [Ubuntu Resolute SRU说明](https://lists.ubuntu.com/archives/kernel-team/2026-September/172562.html)。

本次只核对这些相关报告及本机包记录，没有扩大到其他问题或重新编译内核。

## 实机映射

| 项目 | 实测 |
|---|---|
| 当前内核 | 7.0.0-30-generic / 包7.0.0-30.30 |
| 主桥 | 00:00.0 Phoenix Root Complex 1022:14e8 |
| IOMMU | 00:00.2 Phoenix IOMMU 1022:14e9 |
| SSD路径 | 00:08.1内部GPP → 65:00.3 xHCI → usb2/2-1 → usb-storage → sda |
| xHCI | 65:00.3，1022:15b9，驱动xhci_hcd |
| DMA mask / consistent DMA mask | 64 / 64位 |
| 原IOMMU域 | group21，DMA-FQ；Translated、lazy TLB invalidation |
| USB桥接 | 152d:1561，usb-storage，5000Mb/s |
| BIOS | FA608UH.310，09/08/2025 |
| Secure Boot | enabled |

DMA mask表明控制器可使用64位地址，不代表本次已实测分配到>58位IOVA。
没有采集实际逐次DMA地址或读写SMN寄存器。天选不是原生SATA/AHCI路径，
不能仅凭相同SoC家族或iommu模式判定为同一缺陷。

## 已安装补丁覆盖

读取的是`linux-modules-*/changelog.Debian.gz`，不是只有签名打包信息的
`linux-image-*/changelog.Debian.gz`：

- 7.0.0-30：没有2166838或enhanced-atomics修复记录，当前kallsyms未发现相应函数名。
- 7.0.0-44：变更记录在7.0.0-41.41部分包含
  `x86/PCI: Disable enhanced atomics on AMD NBIO 7.7 and 7.11`及2166838相关条目。
- 这证明包变更记录覆盖该修复，不证明每个相关寄存器在本机均成功修改；
  44内核也已在此前实测出现读取异常。

## 单次iommu=pt启动与结果

默认模式boot ID：`887d18b2-0a98-471c-a378-3915b257910c`。
PT模式boot ID：`9dfeb3f9-9194-4de0-bea3-bca005291d84`。

实机命令行保留原参数并追加`iommu=pt`；启动日志明确：
`iommu: Default domain type: Passthrough (set via kernel command line)`。
group21变为`identity`；USB物理路径和速率不变，DMA mask仍64位。

启动前置校验脚本时报错：
`ImportError: Frozen object named '_frozen_importlib_external' is invalid`，
随后`Fatal Python error: _PyImport_InitExternal`。

对`/usr/bin/python3.14`作一次有界诊断：

| 读取 | SHA-256 |
|---|---|
| buffered | `a90d0b337178dddb9236743b791d465609a3447769119e96b0b330137441738b` |
| O_DIRECT | `52e0a13e60a981d8c4b6478be2ba5176f69da07948a056bf49cf6f077e30cb41` |

buffered MD5也与dpkg提供的包校验值不符。使用fusion Python仅采集解释器诊断，
没有将其替代原13资产测试的系统Python。观察到读取差异后立即停止，未通过
清缓存或重装后重跑来改变本轮结果。

## 证据

Linux和Mac均保存于`runs/ops/r45-linux-migration/iommu-control/`：

- `translated-baseline.json`：PCI身份、DMA mask、域、补丁包记录。
- `translated-kernel.log`：默认模式启动日志。
- `pt-interpreter-failure.json`：实际PT启动参数和解释器读取差异。
- `pt-kernel.log`：PT模式完整启动日志。

当前保持训练停止，后续控制实验由用户决定；不自动永久启用iommu=pt。
