# 单项独立验收 2：Stage2

初版反例见同目录 INDEPENDENT_REVIEW.md。此次在临时目录按下列 SHA 独立复验，不改天选、不启动正式计算、不申请当前 GPU 锁；Linux systemd 读原实现人的独立故障注入回执，不把模拟覆盖表述为真实执行节省。

## Stage2：50421ae52a5967291b04e55b8cb3c24e1a2e03fe 通过窄授权

- 只读核对实际 Stage2 recovery / K 控制和 K 评分入口 SHA、首轮和两份 CPU 侧车回执绑定，及真实 K spec SHA 82f3bdda…；对应 #83、#84，均未领取。仅此路径可改，原 worker 和其它任务不动。
- 78409be 原 7 测通过，但独立注入 250 µs 的双采样正差会误停、exit=-9/error=None 会误放。50421ae 修复后重跑 9/9 原测通过。另用 test_gate.fixture 注入 6 项：cpu_core_seconds / wall_seconds 正 250 µs 只记录采样差、各负 250 µs 均拒；GPU 正 250 µs 拒；export-dcr exit=-9/error=None 拒。硬上限不变。transport_gate SHA256 6e92a19d250f0d97925ae17f30a3d32851664ca722a4e376de9b7fa53a18e50a 与安装器一致。
- COMPLETE 和非完整均核 dispatch、终态与资源；只有完整五组收据、退出码和哈希相符才认完整。PRIMARY_ONLY 只授权原 K 读取已证实的主组，不把其它失败变成成功。真正安全前提不明时仍拒绝放行；不是全局去阻塞改造。

在 50421ae 目录下运行 python3 -B -m unittest -v test_gate test_install_gate；另行执行如下隔离脚本。

```python
from test_gate import fixture,contract
for field,diff,allow in [('exit',-9,False),('wall_seconds',.00025,True),('cpu_core_seconds',.00025,True),('gpu_lock_seconds',.00025,False),('wall_seconds',-.00025,False),('cpu_core_seconds',-.00025,False)]:
    d=fixture()
    if field=='exit': d[1]['phases']['export-dcr'].update(exit=diff,error=None)
    else:d[1]['cumulative'][field]+=diff
    try: ok=contract(*d)=='PRIMARY_ONLY'
    except AssertionError:ok=False
    assert ok==allow,(field,diff,allow)
    print(field,diff,'admitted' if ok else 'rejected')
```
