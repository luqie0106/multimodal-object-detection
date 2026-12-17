# OWLv2 仅未领取单项独立验收

固定提交 [8ab248a83196211a648a572b1e8332da85cfff6d](https://github.com/luqie0106/multimodal-object-detection/tree/8ab248a83196211a648a572b1e8332da85cfff6d/research/queue_phase_audit_20261217) **通过单项试点条件**。本验收不写天选队列、不运行模型、不取项目 GPU 锁。Stage2 与本结论无依赖，见同目录 STAGE2_ACCEPTANCE.md。

- b730684 真实状态入口在天选及隔离 Mac 均因导入不存在的 active 而失败；8ab248a 改用 is_active。原 v3 目录执行 python3 -B pilot_status.py → queued/GPU_PENDING、无正式回执，python3 -B install_owl_trial.py check → #92 仍未领取。天选与 GitHub pilot-source.json 均为 0495d3977aca7dced91c8927c4ab2449d28efca4fe2ee232809061f88b442819。
- Mac Python 3.14.2 使用该 SHA 目录临时副本，python3 -B -m unittest -v test_phases audit_v2 test_pilot_status，14/14（5 阶段、6 独立、3 状态）。另用真实状态入口、隔离合成文件和模拟 unit 注入四种状态，依次得到 UNRECONCILED_ENGINEERING_FAILURE、TERMINAL_RECEIPT_NEEDS_REPUBLICATION、COMPLETE、UNVERIFIED_RECEIPT_CONFLICT。脚本见下。
- 原 b730684 的 Linux 12 组真实 systemd 隔离尾段回执：真实 lease 通过；资源等待超时 DEPENDENCY_UNMET；reserve 异常或超时、评分异常、SIGKILL、实际 OOM、交接原子写中断、旧 invocation、终态发布者中断、交接监督器被杀均有明确收口。阶段 COMPLETE 写出后发布中断，可无重算恢复同一 complete；冲突内容拒绝覆盖。交接/控制器掉账时只报下界与 unknown。另核实际隔离 flock / FD 与 cgroup 子进程退净；**无真实模型 CUDA 验证或真实交接延迟实测**。
- 静态确认 GPU 仍为同一原锁，infer 继承 FD、核设备 inode/PID、同 cgroup 子进程已退出、CUDA 列表空与真实资产 SHA 均在放锁前检查。CPU 同一独立组等待资源和评分，状态绑定原任务、boot、调用、实际 PID 与落盘交接和 CPU settlement；丢失 owner 时只做回执恢复，不重跑已封存 GPU。单项尾段未核完前不能报科研成功。
- 复验范围是保护原授权的一次 OWLv2；不是任意其它队列项的通用授权，也不能预扣 ETA。未领取时按原锁仅恢复该项入口；领取后限核收，不整项回滚重跑。

## 复现：在 8ab248a 的 research/queue_phase_audit_20261217 隔离副本下运行

### audit_v2.py

```python
"""Independent OWL acceptance. Offline: no unit starts, no live paths, no GPU."""
import json, os, sys, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import owl_pilot as o
from phase_contract import Journal, atomic, boot_id, sha, mono

class Acceptance(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=p=Path(tmp.name).resolve()
        self.j=j=Journal(p,'mock',o.FROZEN,o.CAPS,o.GPU_ASSETS,o.CPU_ASSETS)
        self.inv='b'*32
        for obj in (patch.multiple(o,JOB=p,J=j),patch.object(o,'sysrun',side_effect=AssertionError('no relaunch')),
                    patch.object(o,'unit',return_value={'ActiveState':'inactive','MainPID':'0'}),
                    patch.object(o,'drained',return_value=True),patch.object(o,'current_fifo'),
                    patch.object(sys,'argv',['mock.py','dispatch',o.FROZEN,'hash']),
                    patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':'','MMD_PILOT_MANIFEST':'hash'})):
            obj.start()
            self.addCleanup(obj.stop)
        start=mono()
        atomic(p/'pilot-dispatch-pre.json',dict(boot_id=boot_id(),start_ns=start,prep_cpu_ns=22,
             dispatch_cpu_ns=4,manifest=o.FROZEN,unix_ns=100))
        j.prepare(start)
        j.claim('gpu',o.MODEL_UNIT,'a'*32)
        for k,path in o.GPU_ASSETS.items():(p/path).write_text('mock '+k)
        r=j.gpu_ready(o.MODEL_UNIT,'a'*32,o.GPU_ASSETS,dict(cpu_ns=30,wall_ns=1010,gpu_ns=543,disk_bytes=100),True)
        atomic(p/'pilot-gpu-release.json',dict(invocation='a'*32,unit=o.MODEL_UNIT,boot_id=boot_id(),
             lock_hold_ns=543,all_gpu_children_reaped=True,cuda_empty_before_release=True,
             native_seals={k:v['sha256'] for k,v in r['assets'].items()}))
    def test_interrupted_gpu_sealed_no_reexecution(self):
        o.dispatch()
        c=o.read(self.root/'complete.json')
        self.assertTrue(c['resources_partly_unknown'])
        self.assertNotEqual(c['phase_outcome'],'COMPLETE')
        self.assertEqual(c['assets']['raw']['sha256'],sha(self.root/o.GPU_ASSETS['raw']))
    def test_missing_receipt_reconstruct_once(self):
        self.j.claim('cpu',o.TAIL_UNIT,self.inv)
        o.reconcile()
        p=self.root/'complete.json'
        self.assertTrue(o.read(p)['resources_partly_unknown'])
        first=sha(p)
        p.rename(self.root/'first.json')
        o.reconcile()
        self.assertEqual(sha(p),first)
        atomic(p,{'outcome':'foreign'})
        with self.assertRaises(ValueError):o.reconcile()
        self.assertEqual(o.read(p),{'outcome':'foreign'})
    def test_live_service_not_lost(self):
        with patch.object(o,'drained',return_value=False):
            with self.assertRaises(ValueError):o.reconcile()
        self.assertFalse((self.root/'complete.json').exists())
    def test_ack_not_pid(self):
        info={'InvocationID':self.inv,'MainPID':'123','ActiveState':'active'}
        with patch.object(o,'unit',return_value=info):
            self.assertFalse(o.accepted())
            a=dict(unit=o.TAIL_UNIT,invocation=self.inv,pid=123,boot_id=boot_id(),
              gpu_release_sha=sha(self.root/'pilot-gpu-release.json'),assets=o.handoff_seed()['native_seals'],ready_ns=mono())
            ack=self.root/'pilot-handoff-accepted.json'
            atomic(ack,a)
            self.assertEqual(o.accepted(),a)
            atomic(ack,dict(a,invocation='f'*32))
            self.assertFalse(o.accepted())
            atomic(ack,dict(a,assets={}))
            with self.assertRaises(ValueError):o.accepted()
    def test_asset_drift_blocked(self):
        (self.root/'native.jsonl.gz').write_text('changed')
        with self.assertRaises(ValueError):self.j.verified_inputs(o.GPU_ASSETS)
    def test_wall_cap_no_false_success(self):
        self.j.claim('cpu',o.TAIL_UNIT,self.inv)
        z=self.j.read()
        m=dict(cpu_ns=100,wall_ns=o.CAPS['wall_ns']+1,gpu_ns=0,disk_bytes=230)
        s=self.j.finish_after_exit('cpu','FAILED','timeout',True,z['claims']['cpu'],m)
        self.assertTrue(s['events'][-1]['over_budget'])
        self.assertEqual(s['resources']['cpu_ns'],130)
        self.assertEqual(s['resources']['gpu_ns'],543)
        self.assertEqual(s['status'],'FAILED')

if __name__=='__main__': unittest.main(verbosity=2)

```

### 四项状态投影

```python
import os, tempfile, sys, json, runpy,io
from pathlib import Path
from contextlib import redirect_stdout
from unittest.mock import patch
import owl_pilot as o
from phase_contract import *
with tempfile.TemporaryDirectory() as td:
 p=Path(td).resolve()
 j=Journal(p,p.name,o.FROZEN,o.CAPS,o.GPU_ASSETS,o.CPU_ASSETS)
 q=p/'state.json'
 atomic(q,dict(tasks=[dict(spec={'id':p.name},status='done')]))
 def status():
  s=io.StringIO()
  with redirect_stdout(s):runpy.run_path('pilot_status.py',run_name='__main__')
  t=json.loads(s.getvalue())
  print(t['science'])
  return t['science']
 with patch.multiple(o,JOB=p,J=j,ORIG_QUEUE=q),patch.object(o,'unit',return_value={'ActiveState':'inactive','MainPID':'0'}),patch.object(o,'drained',return_value=True):
  start=mono()
  atomic(p/'pilot-dispatch-pre.json',dict(boot_id=boot_id(),start_ns=start,prep_cpu_ns=22,dispatch_cpu_ns=4,manifest=o.FROZEN,unix_ns=100))
  j.prepare(start)
  j.claim('gpu',o.MODEL_UNIT,'a'*32)
  for k,path in o.GPU_ASSETS.items():(p/path).write_text('mock '+k)
  j.gpu_ready(o.MODEL_UNIT,'a'*32,o.GPU_ASSETS,dict(cpu_ns=30,wall_ns=1010,gpu_ns=543,disk_bytes=100),True)
  assert status() not in ('COMPLETE','CPU_PENDING')
  j.claim('cpu',o.TAIL_UNIT,'b'*32)
  for k,path in o.CPU_ASSETS.items():(p/path).write_text('mock '+k)
  s=j.terminal('cpu',o.TAIL_UNIT,'b'*32,'COMPLETE',o.CPU_ASSETS,dict(cpu_ns=40,wall_ns=1231,gpu_ns=0,disk_bytes=130),True,'ok')
  assert status()!='COMPLETE'
  o.record_complete(s)
  assert status()=='COMPLETE'
  atomic(p/'complete.json',{'outcome':'foreign','phase_sha':'wrong'})
  assert status()!='COMPLETE'
```
