# R45 Linux 恢复准入记录（2026-12-05）

## 当前结论

**评分预检、78项存储检查、R45两步续训及NVMe输出验收均已通过；正式续训服务已启动，正在确认1616之后的稳定更新。**

### 最新：用户完成NVMe授权及输出权限修正

用户执行v3授权脚本，按UUID`460EC9430EC92D2D`建立私有rw backing、Windows只读view、
新Linux输出bind。固定26项1616续训文件复制及SHA核对完成，原SSD/Windows恢复资产保留。
初次NTFS验收因新输出目录为`root:root 0700`而PermissionError，未启动训练。
用户随后执行固定范围`fix_nvme_output_owner.sh`，只修正本次新目录/复制文件权限；
终端先回显原失败日志，最终`passed=True`，不是再次失败。

实际`/mnt/mmdtraining/r45-large-1616-01/nvme-storage-accepted.json`已取回Mac：
64MiB原子替换、文件/目录fsync、普通/O_DIRECT SHA全部通过，UID=1000，
Windows view/项目源码只读、私有backing不可访问。测试SHA
`b63f61d6928a63935538234e58d08a68b398a97856788ea28a454276fc1c1a6c`。

`mmd-r45-nvme.service`于Windows/Linux主机时间2026-12-05 23:52:38 CST启动；
评分预检与admission-guard退出0，已进入`linux_runtime.py train --resume`。
输出`/mnt/mmdtraining/r45-large-1616-01`；系统、环境、源码仍在870 EVO。
不新增Best/Last策略之外的检查点。启动观察使用文件更新事件，等待1618起至少8个
稳定正式更新才开始归档；此记录时尚未认定稳定更新完成。

历史归档仅固定4份无生产引用的早期两epoch YOLO smoke Last，共461548334字节；
源码`archive_copy.py`使用nice19、idle I/O、串行总读写2MiB/s，源/复制流/目标普通及
direct SHA一致才标记已验证。更新时长增加25%、更新停滞、连续低GPU或到保存/验证
边界时停止归档I/O，不重试、不删除部分证据、不打断训练。源资产删除授权为false。

### 最新：R45两步续训准入通过，保留1616安全切换边界

`mmd-r45-dual-usb2-admission`正常结束，退出码0，耗时32分5.842秒（包含隔离复制、
恢复审计、两步计算、写后双路径校验及原件保护复核）。新运行树：
`/home/luqie/projects/mmd/runs/ops/r45/large-1024-linux-usb2-01`。

- `accepted.json`明确`passed=true`、`original_assets_unchanged=true`。
- 1614恢复后的model/EMA、AdamW、scheduler与RNG检查通过；worker/main样本重放一致。
- 实际完成1615/1616，样本cursor为25840/25856，AdamW、EMA与scheduler计数一致。
- 新1616检查点3679801619字节，SHA
  `e0bcfcd078216c67b72bf4c624cecc42130d37e9c9bbc3b606f64ef1ce771d59`；
  fsync、普通/O_DIRECT、AdamW序列化回读全部通过。
- 第二步29.9797秒，0.5337图/秒；GPU峰值7360MiB、训练平均功耗约84.7W。
  该速度为短验收中的计算更新速度，不包含完整训练周期内的定期保存/验证开销。
- 原1614恢复树和冻结评分资产保持原SHA，未修改冻结训练算法。
- 27份小型回执/日志打包取回Mac，压缩包1529057字节，逐项SHA核验通过；
  `runs/ops/r45-linux-migration/dual-usb2-admission-receipt-01/`。

当前不启动新的正式训练进程，保留用户要求的输出路径切换安全边界。
最新授权范围是“自动清点/复制/校验，统一脚本集中审核，用户亲自sudo执行”：
NVMe读写挂载、持久化、权限隔离、路径切换和任何已有资产删除均尚未执行。
后台归档复制亦未启动，优先完成了本次准入。

布局调查现有证据：NVMe可用34364256256字节（约32GiB），当前ntfs3只读；
`ntfs-3g.probe --readwrite`返回0，`hiberfil.sys`不存在，但`ntfsinfo`因已挂载独占拒绝，
不能把它记为完整离线NTFS健康验收。机械盘D对应UUID`8E401E29401E1913`可用约355GiB。
8秒I/O采样显示验收阶段主要是检查点读取（约300.9MB），训练进程块写0；
仅少量ext4日志/Tailscale后台写。SSD swap.img使用0；内存峰值期间约2GiB换出至zram。
不能把磁盘活动灯持续闪烁等同于SSD持续大量写入。调查回执在
`runs/ops/r45-linux-migration/storage-layout-01/`。

### 2026-12-05 Ubuntu双盘480Mbps启动成功，原13资产准入通过

用户从Windows重启Ubuntu26.04.1，boot ID `df3d9cb4-3946-4099-9891-a0b11a82dd19`，
内核仍`7.0.0-44-generic`，没有添加启动参数。USB `1-4`为480Mbps、usb-storage/BOT。
机械盘`/dev/sda`（序列号W9ABT17C、LUN0），870 EVO`/dev/sdb`（S6PZNX0RC00984J、LUN1）；
根`/dev/sdb1` UUID `4ca2cbc6-4932-4d2d-9c4f-59fe7072377f`，EFI `/dev/sdb2` UUID `3FEE-ED2E`。
根空间可用261GiB，GPU正常。启动日志显示两LUN约2.29秒识别、根约3.03秒挂载，
本次没有根定位或init失败。机械盘现有NTFS卷由桌面自动挂载，尚未迁移资产。

原`storage_check.py`已通过：三轮13项普通/O_DIRECT，共78项全部SHA与文件身份一致，
耗时1979.945秒（33分钟），Fail Fast，不清缓存；
systemd用户单元`mmd-r45-dual-usb2-storage`，远端回执
`runs/ops/r45-linux-migration/dual-usb2-storage-01/`。
本地启动证据`runs/ops/r45-linux-migration/dual-usb2-01/`。
总逻辑读取约61.7GiB，其中至少30.9GiB为O_DIRECT；不降低原准入标准。

本地核对协议与先前失败实验前缀完全一致；Last/Best分别保持可信
`a130db3a…47af1c`/`e95ee5fe…1698`。期间无新增USB、SCSI、ext4完整性错误。

已启动新隔离两步续训流程`linux_admit_resume.sh`，systemd用户单元
`mmd-r45-dual-usb2-admission`；新运行树
`runs/ops/r45/large-1024-linux-usb2-01`，原1614源树保持保护。
准备阶段复制并双路径校验后才进入1615/1616，正式训练尚未启动。
Linux包装层新增`linux_checkpoint_integrity.py`，对原生保存的checkpoint/export执行
fsync、普通/O_DIRECT SHA及文件身份对照，失败即抛错，原始runtime.py及训练参数保持冻结。
两步verify检查写后回执与暂停checkpoint SHA，正式systemd服务须指定本次准入目录。
Mac故障注入验证已确认读路径差异被记录且立即抛错；实际写后/O_DIRECT覆盖将在两步验收完成。

### 2026-12-05 换接口后480Mbps双盘路径：原协议12GiB只读对照通过

用户保持底座供电与双盘槽位不变，仅换USB接口。Windows观察端口从7变为4，
仍为同一`1022:15b9`/`PCIROOT(0)#PCI(0801)#PCI(0003)`控制器和同一根Hub。
USB Hub EX Speed=2，EX_V2 Flags=2（具备SuperSpeed能力、当前未运行SuperSpeed），
端点最大包长从1024变为512，实际协商High-Speed **480Mbps**；测试前后相同。
机械盘仍磁盘1/LUN0，870 EVO仍磁盘2/LUN1，型号、容量、GPT与分区GUID匹配。

通过Windows本地复制原脚本复用相同协议，脚本SHA
`503797c0966f3712d41f73d431b42132a2a87266331b5b97f6ad36c8bba116bf`。
4/32/96/160GiB各1GiB区间、每区间3遍、8MiB无缓冲请求全部完成：

- 实际读取12GiB（12884901888字节），12遍各实际磁盘读1GiB，写入计数均0。
- 408.237秒完成，所有整区间与8MiB块SHA重复一致；各区间128块均非全零。
- 第一处4–5GiB区间三遍SHA都为
  `2484a93388c7deac8a4b4d11e2c98285a36f0840936f2107da024bc02d7a5324`，
  其全部128块SHA也与之前5Gbps测试首遍一致，包括此前发生bit3差异的块。
- 未复现`XOR=0x08、%1024=627、%512=115`指纹；不是独立可信全盘SHA验收。
- 分区布局前后不变；系统新增事件仅BITS服务启动类型信息，无本轮存储/USB错误。
- 诊断进程均已退出、句柄释放。两盘保持在线连接，没有再次安全移除或重启Windows。
- 回执`runs/ops/r45-linux-migration/windows-ssd-raw-port2-01/`，12份文件共106958字节，
  Windows/Mac SHA逐项一致。未传输原始扇区数据，未产生错误样本，未追加实验。

此对照支持“端口/协商速率相关的传输路径”显著影响复现：5Gbps约2.02GiB即失败，
480Mbps完成12GiB未见差异。但端口与链路模式同时改变，不能单独定位JMS561、USB3
信号路径或xHCI内部，也不能宣称永久修复。Ubuntu26.04仍为最终目标；下一次经用户
安排的双盘冷启动应保留该连接，不先叠加rootdelay/rootwait/init=。Linux启动、资产
完整性与冷启动复验仍未执行，正式训练/归档迁移继续等待准入。

### 2026-12-05 Windows双盘热插入与870 EVO原始扇区失败；已安全移除待换接口

热插入前机械盘连续10秒零读写。插入870 EVO后，PnP在05:30:54.428 UTC同时移除
ST1000DM机械盘与`USB\VID_152D&PID_1561\67020021092B`桥接器；05:31:01.732重新
枚举桥接器，约7.3秒后恢复，两盘分别在05:31:01.902/01.920启动。
机械盘LUN0（磁盘1、D/E/F/G），870 EVO LUN1（磁盘2、无盘符）。
这证明整个桥接设备经历断连/重新枚举，不是仅新增第二盘；不能仅凭该事件判定
电气掉电、固件主动重启或主机控制器复位。USBHUB3 ETW已保存，未操作克隆功能。

随后对`PhysicalDrive2`按型号、500107862016字节容量、GPT GUID
`c25d3382-668b-4664-9fbd-0dba9c5ccac8`及原分区GUID核验后，以GENERIC_READ与
FILE_FLAG_NO_BUFFERING读取。固定协议：4/32/96/160GiB各1GiB区间，每区间3遍，
8MiB请求，最多12GiB/15分钟，首错停止。首遍样本只保留于RAM，不是独立可信原件。

在第一个区间第3遍的第3块失败，实际累计读2172649472字节（2072MiB），13.3秒停止：

- 绝对磁盘偏移4316606067，4KiB页号1053858，页内3699。
- 首遍`0x0a`，第三遍`0x02`，XOR`0x08`；%1024=627，%512=115。
- 前两遍整个1GiB SHA一致；首遍RAM样本SHA重查不变；SSD写入计数始终0。
- 仅1字节差异、连续长度1、无整页覆盖，吻合Linux固定bit3清零指纹。
- 因无独立可信原始扇区参考，位翻转方向是相对首遍；可确定重复读取不稳定。
- 原始扇区绕过Linux/ext4，在Windows也复现，因此Linux驱动/页缓存不是必要条件。

两份8MiB样本及回执已保留Windows并压缩取回Mac；压缩包5928437字节，SHA
`8f26d1b7a365f4bac22bb25aabb6a927c3cfd16cf0672fd5063546c4900d02bf`，Mac验证通过。
热插入回执压缩包293152字节，SHA
`c46df29f63f20d46e2945c061875be54729280d5791a8eccd55fd06acb924fcb`。
路径分别`runs/ops/r45-linux-migration/windows-ssd-raw-01/`与`windows-hotplug-01/`。

用户明确双盘冷启动最终为“No working init found”，GRUB曾先报内核加载提示；
暂无完整屏幕照片。不能用该句单独锁定根分区等待问题，也不能以rootwait/rootdelay/init=
掩盖已证实跨系统的数据损坏。用户无备用SATA桥接器，SN580/APFS盒不参与。

按用户要求，未执行后来提出的地址偏移实验，停止额外测试。所有诊断进程已退出、
句柄释放；两盘另行5秒零读写/零队列后，对桥接父设备调用CM_Request_Device_EjectW，
返回CR_SUCCESS=0、无veto。13:42:00+08:00确认Get-Disk仅剩内置NVMe，外置两盘已移除。
底座待用户保持供电/槽位不变，仅换USB接口。重连后必须先核对实际协商速率、PCI/USB路径、
两盘身份/编号，再复用上述原始扇区协议和上限；不修改分区、不写870 EVO、不重启Windows。

### 2026-12-05 Windows + 希捷机械盘对照：本轮未复现

用户换为Windows、同硬盘盒槽位安装希捷1TB机械盘后，通过`ssh tx-win`测试。
回执：`runs/ops/r45-linux-migration/windows-hdd-01/`；Windows保留回执目录
`C:\Users\96451\mmd-hdd-integrity-20261205-01`。

- C盘=PhysicalDrive0，内置`HFS512GEM9X174N` NVMe。
- D/E/F/G=PhysicalDrive1，`ST1000DM010-2EP102` USB机械盘；仅D盘新建测试文件。
- 桥接器仍为`152d:1561`、bcdDevice`0.15`、桥接序列号`67020021092B`；
  控制器`1022:15b9`。USB Hub EX_V2查询确认当前运行SuperSpeed 5Gbps；USBSTOR/BOT。
- Windows本地C盘生成4GiB、512个8MiB块，固定SHAKE256种子并混合随机、bit3强制置1、
  `0x08`与固定模式；每4KiB页嵌入位置身份，每`offset%1024=627`设置bit3=1哨兵。
  Mac独立在内存中计算参考SHA：
  `396be8d2b3e395bfe83214d26658dc98f76dc9294b49764935037babf57a8521`。
- C盘写后fsync，本地复制到D盘（源块逐块校验）再fsync；没有传输完整测试文件。

| 每次读取4GiB | C盘SHA | D盘SHA | D盘实际读取 |
| --- | --- | --- | ---: |
| FILE_FLAG_NO_BUFFERING，8MiB请求 | 正确 | 正确 | 4GiB |
| FILE_FLAG_NO_BUFFERING，1MiB请求 | 正确 | 正确 | 4GiB |
| 普通读取第1次 | 正确 | 正确 | 4GiB |
| 普通读取第2次 | 正确 | 正确 | 0 |

使用VirtualAlloc页对齐接收缓冲区和ReadFile；设备I/O通过IOCTL_DISK_PERFORMANCE计数。
C盘第二次普通读取期间PhysicalDrive0总读量1,679,360字节，包含系统后台活动，
因此只能证明该次内容正确且绝大多数来自缓存，不能声称C盘严格零磁盘I/O。
D盘热缓存严格零物理读成立。8次完整SHA及每块SHA均通过，没有错误样本。

总耗时155.4秒；每盘写4GiB，C盘逻辑读20GiB（含复制源4GiB），D盘逻辑读16GiB，
D盘实际测试读取12GiB；达到固定上限后结束。C/D临时payload及唯一目录已删除，
另行Test-Path确认不存在；分区号/起始偏移/大小对照不变。无新增测试时段系统事件。
启动前已有的USBXHCI companion、磁盘3标识符等告警不应归为本轮新错误。
17份回执文件均通过Windows与Mac间SHA核对。SCP上传内容75,519字节、回收内容164,422字节，
合计239,941字节；另有SSH命令/输出和协议开销未计量。外部测试数据下载及完整4GiB
文件网络传输均为0。Mac仅查阅Windows API文档/头文件。

**结论：** Windows+希捷机械盘+当前桥接器/接口组合通过本轮有界测试，可以作为
按文件SHA校验后存入的历史资产归档副本。该结果不是整盘健康或长期可靠性认证。
相比此前Linux+870 EVO，本轮同时变更了操作系统、设备、文件系统和传输吞吐，
因此不能单独证明870 EVO坏、桥接器无故障或Linux驱动有错；也不能用此结果解除
原Linux训练存储的准入阻断。此次未启动归档搬迁或扩大测试。

### 2026-12-05 定向隔离结论：外置实际读入分支复现单比特清零

同一boot `5c847bb0-6941-48b5-bea1-0e9e205f255e`，保持870 EVO单盘、A槽、
`2-2`接口、`7.0.0-44-generic`。诊断回执与原始样本已取回Mac：
`runs/ops/r45-linux-migration/fault-isolation-01/`。

| 实验 | 结果 |
| --- | --- |
| 10GiB匿名内存，mlock，8种模式，各正反向验证 | 全通过 |
| 10GiB memfd（内核tmpfs），mlock，相同模式 | 全通过 |
| NVMe/SSD各一次3,679,800,403字节普通读取 | 两者固定SHA正确，逐字节一致 |
| NVMe/SSD各一次O_DIRECT读取 | NVMe正确；SSD错误，4字节/4页 |
| NVMe/SSD各两次热缓存普通读取 | 全正确；四次两块盘读扇区增量均0 |
| 4个出错区域，两个锁定缓冲区（含+512字节起点），NVMe/SSD交替共256次 | 每盘1GiB，全正确；达到上限停止 |

内存诊断程序位于tmpfs，测试进程 `read_bytes=write_bytes=0`，
`VmLck=10488368 kB`；系统全局换出224页（896KiB），锁定的测试页不参与换页。
根盘有后台I/O，不能称整台运行系统完全脱离SSD。10GiB约占可见物理内存69%，
两阶段可能复用物理页，不能相加为20GiB独立物理覆盖，也不能排除间歇RAM故障。
跨介质完整读取阶段，两块盘各实读3,679,801,344字节/轮，换入换出均0。

SSD O_DIRECT实测SHA：
`f6f7cb4420c431b8e928c74b1a9155f7dc7f485e96dc2b04c2e8add0cb0843ec`。
同轮NVMe完整SHA仍为可信 `a130db3a…47af1c`，故保存样本的left为正确NVMe，
right为错误SSD。每个差异都保存了两份完整4KiB页面，首错另保存两份8MiB块。

| 文件字节偏移 | 4KiB页号 | 页内偏移 | 正确→错误（十六进制） |
| ---: | ---: | ---: | --- |
| 1914287731 | 467355 | 1651 | 2d→25 |
| 2192396915 | 535253 | 627 | 5a→52 |
| 2534856307 | 618861 | 1651 | 2e→26 |
| 3401803379 | 830518 | 1651 | 28→20 |

全部为bit 3从1变0，XOR `0x08`；连续错误长度均1，每页仅1字节，未见整页覆盖。
这4处与此前记录的5处错误均满足 `文件偏移 % 1024 = 627`。
实际USB IN端点 `0x81` 最大包长1024字节、bMaxBurst=15，与其周期吻合，
但该对应关系本身不能证明某颗芯片或某个传输包缓冲区损坏。
原失败读取未记录目标缓冲区PFN；之后有界缓冲区实验未复现，无法判断错误是否跟随物理地址。

**收敛结论：** 当前可复现错误位于外置SSD的实际读入分支；页缓存不是必要条件，
普通CPU内存操作和内置NVMe路径本次未见同类错误。相同错误区域后续可正确读取，
不支持这些字节固定损坏在介质上。USB桥接/设备侧传输缓冲值得优先实物替换对照，
但尚不能从在线证据分开桥接器、SSD内部控制/缓存及主机xHCI/DMA路径，亦未完全排除RAM。

日志：无新增MCE硬件错误、IOMMU页故障、USB reset/传输错误或ext4错误；
EDAC没有注册的mc计数目录，不能把“没有计数”写成“ECC错误数0”。
启动NVIDIA `Unpatched return thunk`告警、amdgpu可选RAS固件缺失不构成内存硬件错误证据。

定向源码/报告：

- [Linux v7.0 unusual_devs.h](https://github.com/torvalds/linux/blob/v7.0/drivers/usb/storage/unusual_devs.h)
  有`152d:9561`的NO_REPORT_OPCODES条目，无`152d:1561`专用条目。
- [Linux v7.0 xhci-pci.c](https://github.com/torvalds/linux/blob/v7.0/drivers/usb/host/xhci-pci.c)
  未找到`1022:15b9`对应本次单比特清零的专门修复证据。
- [Red Hat 1315013](https://bugzilla.redhat.com/show_bug.cgi?id=1315013)
  是`152d:9561`的UAS问题，不适用于当前已用BOT的`152d:1561`归因。
- [JMS561官方产品简介](https://www.jmicron.com/file/download/971/JMS561.pdf)
  确认该芯片支持BOT与UASP；没有提供本机异常的已知修复证据。
- 已完成的AMD enhanced-atomics修复覆盖与PT对照继续以`MMD_R45_IOMMU_control.md`为准。

终止条件已达到：保存一次明确跨介质差异、完成无I/O热缓存对照，并完成最多每盘1GiB
的同缓冲区对照；停止继续循环读取。下一项最有区分度的动作是保持SSD和主机接口不变，
更换已知可靠、不同芯片的桥接器；若仍复现，再优先离线内存/主机路径隔离。
训练保持阻断。

实现与回执注意：首次`cross_storage_probe.py`版本发现错误后写了`passed=false`，
但进程仍返回0；该次退出码不能作准入依据。后续源码已修正为失败返回2，未因此重跑实验。

### 扩容后最终准入结果（失败）

外置870 EVO已按授权删除sda3并将sda1在线扩展到约457GiB，sda2 EFI保留；
根UUID、起始扇区、Windows NVMe分区表均核验不变，实际重启后26.04从sda1独立启动。
随后重新执行原13项三轮普通/O_DIRECT校验，第一轮前8项通过后，
`formal/native/checkpoints/best.ckpt`普通读取失败：

- 期望：`e95ee5fe3398f42179e01d2e89cfbd42992413a8a808f05aacf30653b83a1698`
- 实测：`ecc28ba5dd90b1f99451057aead0660fe0746a01677cfcf54d66ca94de7f37f2`
- 完成9项、通过8项、失败1项、未执行69项；按Fail Fast停止。
- 后续一次单独`sha256sum`读到last=`6d1918db…f5d78`、best=`96b31d02…b3277a`，
  已记录后停止所有进一步读取；这再次显示当前存储读取结果不稳定。

因此没有启动R45两步准入、没有清理更多资产、没有启动训练。扩容成功不等于
存储准入成功；当前根分区空间已足够，但数据完整性底线不通过，不能继续生产恢复。
失败回执：`runs/ops/r45-linux-migration/expanded-storage-01/`。

### 最新：更换USB接口后的独立文件最小实验

当前26.04/7.0.0-44，SSD仍为活动根盘；USB从2-1改为2-2，仍在同一65:00.3 xHCI下。
24.04分区以ro,noload挂载，仅读取其独立Windows1614样本，不清缓存。
三轮buffered/direct成对读取全部通过、逐字节差异0。随后direct整文件基准及两遍连续
buffered读取也全部通过；第二遍buffered仅3.30秒，期间sda物理读取0、换入换出0，
证明本轮热页缓存读取正确。第一遍buffered为10.28秒。
故“SSD为根盘”“启用Swap”“正常热缓存”均非本次观察到的充分触发条件。
接口更换与恢复正常相关，但同时重启且测试顺序不同，不能确认旧端口或桥接器为根因。
没有错误字节，故没有可报告的页边界/位翻转样本；已停止增加测试。
Mac证据：`runs/ops/r45-linux-migration/port2-readpath-01/`和`port2-warmcache-01/`。

**此前旧USB接口上的关键结果：24.04新分区写后普通回读失败。**
不再诊断旧损坏文件；从只读Windows原件建立独立新样本：原件buffered、O_DIRECT、
复制过程SHA均为正确`a130db3a3369803ac0ddef02f0e551be33bd3b3d0148f2ebcb45d204c947af1c`。
写入`/home/luqie/r45-recovery/last.windows-1614.ckpt`（sda3），3679800403字节，
完成文件及目录fsync和sync。首次buffered回读为
`cc49af679f8d0226911b30585a1d2b4fd1d883add0cd9b395761d77df1c193ec`，即停止。
这排除了“仅旧26.04文件已有损坏”的解释，但未区分写入/存储/回读环节。
Windows和旧分区保持只读；未安装驱动、迁移环境或操作分区。
Mac证据：`runs/ops/r45-linux-migration/new-partition-check-01/`。

用户已授权最终迁移至单一Ubuntu24.04/6.8 GA，但要求先通过完整性准入。
本轮6.8测试失败，按此门槛停止后续迁移、依赖安装、分区和训练操作。
没有进行任何分区删除/移动/扩容，也未改动Windows NVMe。

### Ubuntu24.04已安装环境／6.8对照（当前轮次）

用户明确允许使用870 EVO上另一系统分区的Ubuntu24.04，不再要求整块SSD零写入。
这不是Live USB实验：系统根为`/dev/sda3`（rw），EFI为`/dev/sda2`（rw），
仅原26.04训练资产分区`/dev/sda1`受到只读保护。

- 实际内核`6.8.0-41-generic`，当前系统Python3.12.3。
- IOMMU默认Translated、lazy，原xHCI控制器组为DMA-FQ；USB路径保持不变。
- `/dev/sda1`挂载于`/run/user/1000/r45-kernel68-assets`，使用
  `ro,noload,nodev,nosuid,noexec`；findmnt显示`ro,nosuid,nodev,noexec,relatime,norecovery`。
- 使用Mac已有证据生成固定13项资产清单，保留原顺序和期望SHA。
- 独立脚本`storage_readonly_check.py`从Mac复制到当前系统tmpfs，
  由`/usr/bin/python3 -I -B`执行，不加载26.04分区的Python模块或可执行文件。
- buffered/O_DIRECT读取函数与原`storage_recopy.py`经AST比较完全一致；
  同三轮78项、8MiB缓冲、先普通后direct、首错立即停止。
- CPUWeight50、MemoryMax512MiB；所有测试日志和回执先写tmpfs，随后保存至Mac。
- 不执行fsck/日志回放、修复/重复制、清缓存、安装依赖或训练。

Mac结果目录：`runs/ops/r45-linux-migration/storage-kernel68-installed-01/`。
**结果：第一轮第13项last.ckpt普通读取SHA不匹配，立即停止，退出码1。**

- 计划78项；12项通过、1项失败、65项未执行，耗时42.78秒。
- 预训练权重、train/val注释、data_identity、Best、Best RNG的buffered/direct已通过。
- last.ckpt期望：`a130db3a3369803ac0ddef02f0e551be33bd3b3d0148f2ebcb45d204c947af1c`。
- last.ckpt实测：`3548519ebeeee6c4e9d28fa842f37cb99083efa6f822d62bb4ff6a44ee39f57c`。
- inode、大小、mtime、ctime在本轮不变；分区全过程ro,norecovery，未清缓存。
- 首次读取last就失败，本轮没有last的O_DIRECT结果，也未执行到exported_last。
- 必须区别“当前内容不匹配”与“在6.8本轮内由正确变错误”：本轮不能判定是此前
  已落盘损坏还是6.8仍存在读路径故障。不能据此单独判定内核无关，也不能认为6.8稳定。
- 全部逐项JSON、前后内核日志、stdout/stderr/exit code已取回Mac；
  `comparison.json`核对与原13项协议前缀一致，`receipt-files.sha256.json`绑定回执文件。

解释结论时保留“同SSD、不同系统分区、不同内核/用户态、源分区只读”的条件，
不能把差异完全归因于内核版本。后续需先用可信原件在独立位置建立经过验证的对照输入，
才能区分存量损坏与当前读路径错误；本次已按用户Fail Fast门槛停止。

### 最终磁盘整合前提（仅只读清点，未执行）

当前870 EVO总容量500107862016字节：EFI sda2位于起始位置，原26.04 sda1约344.7GiB，
24.04根sda3约120GiB位于尾部。sda3可用约103GiB，sda1已用约174GiB。
因此不能假设可以先把整个旧分区完整复制到当前根分区再删除；需要可信独立备份及
经确认的离线空间整合方案。最终数据校验、磁盘编号/UUID、EFI归属和备份依据齐全后，
才向用户申请不可逆操作确认。当前准入失败，未推进该阶段。

最新IOMMU对照见`docs/MMD_R45_IOMMU_control.md`：单次`iommu=pt`已确认生效，
但系统Python启动失败且解释器buffered/O_DIRECT读取SHA不同，已停止；
本次原13资产三轮协议尚未启动，不能判定PT模式完整验收通过。

### 内核控制实验（18:33开始）

用户启动保留的旧内核，SSH实际确认`7.0.0-30-generic`；上轮为`7.0.0-44-generic`。
硬盘盒、A槽单SSD、USB接口和线缆保持不变；13项资产inode/大小/mtime/ctime及
原迁移SHA清单一致。未挂载Windows卷，未安装驱动、启动训练或修改系统配置。

复用相同`storage_check.py`和`storage_recopy.py`读取实现、资产顺序、三轮buffered/O_DIRECT
协议及CPUWeight50/MemoryMax512MiB。全部操作为CPU/存储测试，不调用CUDA。

- 控制条件记录：`runs/ops/r45-linux-migration/kernel-30-preflight.json`
- 测试证据：`runs/ops/r45-linux-migration/storage-single-a-kernel30-01/`
- 日志：`runs/ops/r45-linux-migration/logs/storage-kernel30.{stdout,stderr}.log`
- 测试脚本SHA：`a9cc12abc5b55fc9ae1dbc63db4480563ec09484e5cb3bd41a6f44412a34ddc5`
- 读取实现SHA：`34d8d8426ecf082186f9d0c3838d5c21af3d6fe767de28a49714cf4a5049f8ba`
- 基准清单SHA：`71231b10499cb4f98b439d3c148df44b6860361d24ab4089593e48b4efae0a01`

**结果：旧内核仍失败，第一轮第14项O_DIRECT校验错误后立即停止，退出码1。**

- 计划78项；实际完成14项，其中前13项通过、1项失败，其余64项未执行。
- 第一轮`formal/native/checkpoints/last.ckpt`普通读取正确，随后O_DIRECT读取错误。
- 期望SHA：`a130db3a3369803ac0ddef02f0e551be33bd3b3d0148f2ebcb45d204c947af1c`。
- O_DIRECT实际SHA：`470201869c23bc392f4a30b1ed53646f0f7f1695dfc7ea6dd62695402e84edb2`。
- inode、大小、mtime、ctime均未变；无缓存清理和资产写入，失败后未重试。
- 本轮尚未执行到exported_last.pt，不对它在旧内核下的结果作推断。
- `comparison.json`核验同13项资产及顺序、初始文件身份、SHA清单、已执行读取协议前缀
  与上一轮一致；`systemd-result.txt`和`kernel-log-after.txt`保留服务退出及内核日志。

**故障在7.0.0-30和7.0.0-44均复现，因此不能归为7.0.0-44独有问题。
本次O_DIRECT同样失败，异常不局限于普通页缓存读取；仍未确定硬件或内核根因。**
保持CPU/存储测试边界：未安装驱动、启动训练或修改系统配置，等待用户下一轮控制变量操作。

### 单盘控制实验（18:24开始）

用户正常关机后移除机械硬盘，硬盘盒仅保留A槽Samsung 870 EVO；USB接口和线缆不变。
SSH确认系统仅有一块USB磁盘sda，Windows卷未挂载，无训练进程。

执行`storage_check.py`只读三轮普通/O_DIRECT校验，沿用上一轮关键资产及读取顺序，
使用原迁移SHA清单。记录文件inode、大小、mtime、ctime；不重复制、不清缓存、
不修改内核、不执行离线内存检测。回执目录：
`runs/ops/r45-linux-migration/storage-single-a-01`。

只有全部通过才执行独立两步续训准入；任何失败立即停止，等待用户更换USB接口
进行下一轮控制变量实验。

**结果：单盘模式仍失败，已立即停止。**

- 13项资产，计划78次SHA检查；前两轮52次buffered/O_DIRECT全部通过，
  包含last.ckpt、exported_last.pt、Best、RNG、预训练权重和COCO注释。
- 第三轮第53项（第一项）的预训练权重buffered读取失败：
  `weights/pretrained/ltdetr/dinov3_convnext_large_ltdetr_coco_251218_03fe6750.pt`。
- 期望SHA：`03fe6750392daf3ecd32bbab3f144bd5c4d6cdc8bd75635f9e1c5e296e7dd8b0`。
- 实际SHA：`8c3d86af1f18338ac1ce7ce63754e18f298ba9fa82ebca8b9165b832efa4d90c`。
- inode、大小、mtime、ctime均未改变；本轮无资产写入、无清缓存、无训练进程。
- 失败后未再重读异常文件；第三轮其余检查未执行。systemd退出码1。
- 本次启动内核日志的USB reset/I/O error/ext4 error筛选无输出，不能据此排除链路异常。
- 未运行两步训练准入。等待用户更换USB接口后，沿用同一只读脚本和标准执行下一轮。

### SSH恢复后的新证据

2026-12-05 17:56后恢复操作：

- 先前的GPU/磁盘AdamW离线指纹比较完全相等，不能据此证明保存过程正确。
- 重启后PyArrow导入崩溃；包RECORD核验定位到
  `pyarrow/libarrow_substrait.so.2500`损坏。按原版本25.0.1重装后恢复，
  PyArrow全部38项、Torch全部13项、TorchVision全部9项动态库校验通过。
- Linux原始last.ckpt与暂停回执不符；Windows原件再次核验仍为`a130db…`。
  已按用户要求停止损坏副本的AdamW诊断，转为重新复制与读取完整性准入。
- 重启后的桌面自动挂载是可写；已卸载，由用户协助恢复`/mnt/windows`只读挂载，
  `findmnt`已确认`ro`。
- `storage_recopy.py`已删除确认损坏的Linux last.ckpt和admission-04/formal副本，
  从Windows原件重新复制并执行sync。97项迁移清单复检，Best及RNG等其余文件匹配。
- 三轮普通读取及对齐O_DIRECT读取核验**未通过**，第二轮第45项即失败；
  回执目录`runs/ops/r45-linux-migration/storage-recopy-01`。已停止训练，
  未继续优化器诊断或降低校验要求。

### 当前阻塞：无写入情况下缓存读取内容变化

重新复制的last.ckpt在第一、第二轮buffered/direct均匹配原始`a130db…`。
Best和两份RNG侧文件的已完成检查也匹配。
但未被修改的`formal/native/exported_models/exported_last.pt`：

| 检查 | SHA-256 |
|---|---|
| 原迁移清单、第一轮buffered/direct | `02153f93b8335af0e9a1ec216f0db72234cb3205f7f8a2eda8b7e9e745a55e3d` |
| 第二轮buffered | `8887d34519bcee9a2c04360538d40279c7c4279b8360328ca04b4263123fedb6` |
| 随后direct | 与原清单一致 |
| 随后buffered | 与第二轮错误SHA一致 |
| 仅对该文件POSIX_FADV_DONTNEED后buffered | 与原清单一致 |

前后文件大小、mtime、ctime一致，无训练进程。证据表明异常涉及页缓存/内存读取路径；
尚不能区分物理RAM、内存控制器、DMA/驱动或其他系统层原因，也不能直接认定SSD损坏。

最小后续诊断：

- 512MiB独立模式，匿名内存12次和文件buffered/direct各3次通过。
- 4GiB匿名内存3遍通过，systemd MemoryMax5GiB、无swap；非全物理内存测试。
- SMART来自用户执行的只读`smartctl -x /dev/sda`：重映射0、不可纠正0、CRC0、
  无ATA错误日志，温度31°C；USB桥接无法完整返回部分SMART状态。
- Linux系统盘是Samsung 870 EVO，经Ugreen USB桥接`152d:1561`，使用usb-storage。
  启动日志有两次USB reset，但不能凭此确定它就是数据异常根因。
- Windows源卷保持只读。没有重新启动两步续训或正式训练。

**当前按用户指示进行单盘/USB接口控制变量实验，暂不执行离线内存检测。
不能把清缓存当修复，也不能通过反复重跑碰通过。**
既往GPU算子失败和训练状态保存失败须在底层稳定后重新确认，当前不据此升级依赖或更改训练算法。

Linux：`tx`，`/home/luqie/projects/mmd`。Windows 原正式目录
`runs/ops/r45/large-1024-04/formal` 保持暂停于 1614，所有试运行均使用独立复制目录。
Windows 暂停回执对应 `last.ckpt`：
`a130db3a3369803ac0ddef02f0e551be33bd3b3d0148f2ebcb45d204c947af1c`。
保留 `best.ckpt`、`best.r45-rng.pt`、所有原始日志及暂停归档。

## 环境与源码

- Python 3.10.20；fusion 中已经安装 torch 2.7.1+cu128、torchvision 0.22.1+cu128。
- `.r45-envs/ltdetr/bin/python` 是独立 venv，通过 `r45_runtime.pth` 引用上述固定 Torch。
- `setup_linux.py` 从只读 Windows R45/R11 distribution metadata 生成约束安装；
  LightlyTrain 0.18.0、lightly 1.6.1、Lightning 2.6.6、numpy 2.2.6、
  transformers 4.51.3、scipy 1.15.3、pillow 12.3.0、safetensors 0.8.0。
- 生产评分使用同一个明确解释器，scikit-learn 1.7.2、joblib 1.5.2。
- `pip check` 通过；LightlyTrain 14 个审计源码 SHA 全部匹配原清单。
- Linux Git HEAD 是旧基线 `2083d5b`，迁入工作文件包含 R45；首次读取时全部12个
  R45 文件与 Windows 暂停回执完全一致。Mac 源码基准是 `afde106`。
  未重置 Linux 的用户迁移文件或替换其 Git 历史。

## 评分跨平台修复（已验收）

五个 V30 场景折模型的 R44 adaptation 回执仍记录 Windows 绝对路径。
五个 Linux 模型均已存在，原 SHA 全部匹配。另发现 freeze.json 的源码键使用反斜杠。

`evaluate.py` 的只读路径解析层现在：

1. 将已知 `projects/mmd/runs/...` 下 Windows 绝对路径映射到仓库相对路径。
2. 对冻结源码的相对路径规范化分隔符。
3. 继续逐项检查原 SHA，保留全部原始 adaptation/freeze/source 字节；不重新拟合模型。

原 adaptation/report.json SHA：
`18fbf9c47c894ae4ef7f7d6bb39db07880850089e4e677e4349ed36a1e48eb33`。

实际执行：

```bash
.r45-envs/ltdetr/bin/python -B research/r45/evaluate.py --check \
  --asset-root /home/luqie/projects/mmd \
  --output runs/ops/r45-linux-migration/scoring-check
```

退出码 0；回执 `runs/ops/r45-linux-migration/scoring-check/report.json`。
验证范围包括 H600、冻结候选资产、源码封印、五个35维 V30折模型及五个32维 RealCredit 模型。
这是评分前置资产/依赖验收，最终6300步候选尚未生成，不能冒称已执行终点评分。
`run_linux.sh` 在训练前重新运行预检，并要求 `linux_admission.py guard` 成功；
训练完成后沿用原 export-final/score-final/export-best/score-best 链。

## GPU 与实训阻塞

CUDA runtime 12.8，计算能力12.0，wheel包含sm_120。BF16矩阵前向/反向通过，
相对FP64误差约0.002878。独立20秒矩阵测试约27.52 TFLOP/s，峰值69.12W。
这不是训练吞吐量。

1. `admission-01`：恢复时模型/EMA全部张量、AdamW、Scheduler、参数映射、
   Python/NumPy/CPU/CUDA RNG检查通过；首次EMA foreach-add报无可用kernel image。
2. `admission-02`：全局CUDA_FORCE_PTX_JIT可运行foreach-add，但实训conv2d失败；弃用。
3. `linux_runtime.py`：仅将EMA批量add换成逐张量add_，保留原foreach-mul和顺序。
   `ema_kernel_check.py` 在7种形状、5个时钟点与原生PTX foreach结果逐位一致。
   不改变冻结runtime.py、梯度累积、精度、学习率、EMA衰减或样本顺序。
4. `admission-03`：实际更新1615/1616完成；游标25840/25856；第二次更新30.0626秒
   （约0.5322张/秒），峰值reserved 7202MiB。随后保存的严格AdamW指纹比较失败，
   因此没有accepted.json，不得启动正式任务。

`admission-03` 输出的 last.ckpt 自身时钟为1616、cursor25856、EMA1616，moment均finite；
**尚未证明其与保存前状态逐位一致，不能替代原1614恢复点。**
诊断入口 `fingerprint_check.py` 对 GPU→CPU 和磁盘状态的原始字节SHA及统计字段分别比较；
后续验收已增加 `fingerprint-N.json` 落盘以定位第一次差异。
日志另有libpng CRC提示；原生加载器有PIL回退，后续应核对对应样本的原始字节/解码证据。

## 后台与监控

实机准入通过user systemd运行，CPUWeight80、MemoryHigh10GiB、MemoryMax12GiB、
MemorySwapMax2GiB、OOMPolicy=stop；stdout/stderr分开、退出码独立落盘。
`loginctl` linger已启用。未修改内核、GRUB、驱动或Secure Boot。

`linux_service.py` 是正式服务安装入口，当前尚未执行安装/启动。
采用按权重动态CPU调度，无固定核绑定；停止时先请求优化器边界保存。
正式运行应使用独立Linux正式目录，保留Windows原始恢复树。

Linux监控采样器 `tools/tx_monitor/linux.py` 和5分钟timer已部署，完全独立于训练；
保持原Worker的字段/接口，不导入Torch。当前只完成本地采样，云端上传缺可用WRITE_TOKEN，
Windows DPAPI不能直接在Linux复用。代理网络也待独立修复，不是训练硬依赖。

## 下一步

SSH已恢复；当前前置阻塞变为上述读路径完整性问题。先解决并通过存储/内存准入，
之后才执行：

1. 只使用从Windows原件重新复制且通过普通/direct三轮校验的新副本，
   不继续分析已确认损坏的检查点，不关闭AdamW原始字节核验断言。
2. 重跑独立1614→1616准入，保存完成后执行 `linux_admission.py verify`。
3. 通过后固化兼容源码SHA、EMA核验、评分回执，设置正式启动所用admission目录。
4. 独立Linux正式目录从原1614检查点恢复，安装systemd服务，验收日志/退出码/资源上限。

主要证据位于Linux `runs/ops/r45-linux-migration/`；本地单元测试覆盖路径转换、
未知Windows根拒绝、原SHA变化拒绝、冻结封印及监控状态区分。
