# 1024/1280 全图训练：FP32 边界恢复

状态：CPU 真实入口回归通过、冻结 spec 已封存；本回执不表示已入队或启动。原失败回执 [fb05fed](./RESULT.md) 保留。授权 Sentinel_3f76bb0744e481918cfc2c33ee0685b4。没有更改策略、既有资产、队列或正在执行的 GPU 服务。

## 最小改动

两尺寸训练 transform 同步包裹原 Resize。仅对 Resize 前有限、合法、严格正面积的 XYXY 框，在原坐标精确位于图像边界且 Resize 后仅越出恰好一个 FP32 ULP 时恢复到边界。原 Resize 保持图像和其他字段不变；不做通用 clipping，不放宽原 Sanitize 边界／面积条件。验证及推理入口均未改。真正空 GT 不消费优化步、不静默跳图、不屏蔽或禁用 DN，在原训练入口报尺寸、步号、图 ID 后停止，单列为真实空 GT 诊断。更远步数仍有真实空 GT 风险。

原 1024/1280 第32步及 1280 第155步没有可起训的完整状态；独立恢复按同冻结亲本、随机种子、六个固定评价入口，从头运行，原 GPU/CPU/墙钟累计上限不重置。原结果目录保留；恢复目录相互独立。

## CPU 回归与资源回执

- 合成测试：单 ULP 纠回；原框非法、内点、两 ULP 越界、退化、合法内框均不做不当修正；真实空框仍空，原 one_update 明确停止。第一次测试本身误将第二行的合法 Y 轴修正计为预期“不变”，修正的是测试预期，保留首败日志、计入预算。
- 两个尺寸各真实回放 156 个同顺序训练数据批次。1280 的 155 个已记录 ID 逐项一致，1024 的 32 个已记录 ID 逐项一致。两个尺寸各有 1,026 个 Resize 输入框。未经修复时 1280 保留 1,025、1024 保留 1,026；修复后均保留 1,026。1280 唯一改变为 image_id 109 的 x2=1280.0001220703125→1280，其他 1,025 个框的坐标及清理命运不变。1024 普通样本零变化。第156图 1280 输入有限、标签数从0恢复为1；1024 输入有限且原本就是1。CPU 回归结束 torch.cuda.is_initialized()=False。
- 原正式失败 GPU 75.415846 s、CPU 96.636358 核秒、墙钟75.417866 s、磁盘28069 B。首轮合成测试 2.11 核秒、墙钟2.46 s、RSS693572 KiB；完整回归 51.71 核秒、墙钟47.18 s、RSS777496 KiB；两轮GPU 0。恢复启动前已计 GPU75.415846 s、CPU150.456358 核秒、墙钟125.057866 s。两次原诊断仅作为另案 CPU 排查，未精确核算的核秒不伪填。
- 服务仍使用 GPU 累计硬限 7200s、CPU 10800 核秒、墙钟 9600s、RAM 9 GiB、CUDA reserved 6.8 GiB、磁盘 6 GiB、无 swap，前次输出计入；原服务内部安全余量保留。恢复服务根据封存 CPU 回执生成 RuntimeMaxSec=9474，实际 GPU 剩余硬限 7124.584154s、CPU10649.543642核秒。

## 封存与回退

新源路径：`runs/research/ecdet-highres-fullimage-prep-20261217a/pair-v2-border-r1`，结果路径：`runs/research/ecdet-highres-fullimage-recovery-20261217a/result`。在新源目录执行 `sha256sum -c SHA256SUMS` 已通过。清单 SHA256 `0a64a06342ca2ae692c78bebc3e379a5097f5a05d14c89eb4c378c609b91b3e2`；`queue.ready.json` SHA256 `7ce4ffab5e833cd4715000379631d3426574587cbd5b364e89acdba78a00f1d9`。无需恢复旧代码；若尚未启动，仅保持或撤回独立候选队列项，旧失败产物与原队列 worker 均未改。

## 相对已归档原件的补丁及测试

```diff
--- paired.py.original	2026-12-17 21:34:36
+++ paired.py	2026-12-17 21:34:36
@@ -79,6 +79,10 @@
     x,targets=batch
     assert tuple(x.shape)==(1,3,side,side)
     image_id=int(targets[0]['image_id'].item())
+    if not len(targets[0]['labels']):
+        raise FloatingPointError(
+            f'empty GT after unchanged sanitization: side={side} step={step+1} image_id={image_id}; '
+            'no batch skip, no empty-DN loss override')
     x=x.to(device); targets=[{k:v.to(device) for k,v in t.items()} for t in targets]
     for group,lr in zip(opt.param_groups,base):group['lr']=lr*min(1.,(step+1)/200.)
     opt.zero_grad(set_to_none=True)
@@ -119,6 +123,8 @@
         model=c.model
         model.load_state_dict(checkpoint_preload(parent,model.state_dict(),side),strict=True)
         self.dl=c.train_dataloader
+        from border_resize import install
+        install(self.dl.dataset)
         assert len(self.dl.dataset)==1400
         self.ids=[]; self.elapsed=0.;self.cuda_elapsed=0.;self.iterator=None
         self.reserved=0; self.allocated=0
--- launch.py.original	2026-12-17 21:34:36
+++ launch.py	2026-12-17 21:36:17
@@ -2,9 +2,24 @@
 import json, os, math, subprocess, sys, time, signal, traceback
 from pathlib import Path
 from paired import ROOT, DENSE, SIZES, digest, save, run_training
-HERE=ROOT/"runs/research/ecdet-highres-fullimage-prep-20261217a/pair-v1"
-RELEASE='Sentinel_6d09b83faaa48191a5a09ce6f8fdf294'
-RUN=ROOT/'runs/research/ecdet-highres-fullimage-20261217a'
+HERE=ROOT/"runs/research/ecdet-highres-fullimage-prep-20261217a/pair-v2-border-r1"
+RELEASE='Sentinel_3f76bb0744e481918cfc2c33ee0685b4'
+RUN=ROOT/'runs/research/ecdet-highres-fullimage-recovery-20261217a'
+ORIGINAL=ROOT/'runs/research/ecdet-highres-fullimage-20261217a/result/complete.json'
+ORIGINAL_SHA='c273861f9b462282525ba8cd345d55386bea13d0b24ece9dbeda2faf068fdefa'
+def carry():
+    if digest(ORIGINAL)!=ORIGINAL_SHA:
+        raise RuntimeError('historical failure receipt identity changed')
+    x=read(ORIGINAL)
+    assert x['outcome']=='ENGINEERING_STOP' and x['stage']=='paired_train_export'
+    preps=list(HERE.glob('cpu-regression*.time.json'))
+    assert preps and read(HERE/'cpu-regression.time.json')['exit_code']==0
+    r=[json.loads(p.read_text().splitlines()[-1]) for p in preps]
+    return dict(gpu_s=x['queue_gpu_lock_seconds'],
+                cpu_s=x['cpu_s']+sum(t['user_s']+t['system_s'] for t in r),
+                wall_s=x['wall_s']+sum(t['wall_s'] for t in r),
+                disk_bytes=x['disk_bytes'])
+
 OUT=RUN/'result'
 PY=ROOT/'.r45-envs/ltdetr/bin/python'
 PROD=ROOT/'runs/ops/r45-production-20261207/prodenv/bin/python'
@@ -21,7 +36,7 @@
         gpu=False,directory=str(RUN/'fifo'),terminal_receipt='result/complete.json',
         stages=[dict(name='paired',argv=['/usr/bin/systemd-run','--user','--wait','--pipe','--collect',
         '--unit=mmd-'+RUN.name,'--service-type=exec','-p','MemoryMax=9G','-p','MemorySwapMax=0',
-        '-p','CPUQuota=200%','-p','Nice=10','-p','IOWeight=25','-p','RuntimeMaxSec=9600',
+        '-p','CPUQuota=200%','-p','Nice=10','-p','IOWeight=25','-p','RuntimeMaxSec='+str(math.floor(9600-carry()['wall_s'])),
         '-p','TimeoutStopSec=10','-p','UMask=0077','-p','WorkingDirectory='+str(HERE),
         str(PY),'-Bu',str(HERE/'launch.py'),'--supervise',ref])])
 
@@ -56,11 +71,13 @@
     t0=time.monotonic()
     cg=Path('/sys/fs/cgroup')/Path('/proc/self/cgroup').read_text().strip().split('::')[-1].lstrip('/')
     if not cg.name.startswith('mmd-'+RUN.name):raise RuntimeError('requires dedicated FIFO unit')
+    earlier=carry()
     OUT.mkdir(parents=True,exist_ok=False)
     env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1',
          'HF_HUB_OFFLINE':'1','MMD_HR_RELEASE':ref}
     receipt=dict(outcome='ENGINEERING_STOP',approval=ref,gpu_lock_seconds_cap=7200,exit_code=1,
-                 test1000_read=False,queue_gpu_lock_seconds=0.)
+                 test1000_read=False,queue_gpu_lock_seconds=0., original_receipt_sha256=ORIGINAL_SHA,
+                 prior_charged=earlier)
     def costs():
         stat=dict(s.split() for s in (cg/'cpu.stat').read_text().splitlines())
         return dict(cpu_s=int(stat['usage_usec'])/1e6,wall_s=time.monotonic()-t0,
@@ -72,8 +89,9 @@
         try:
             while proc.poll() is None:
                 c=costs()
-                if (c['cpu_s']>=10790 or c['wall_s']>=9585 or c['disk_bytes']>=6*2**30
-                    or gpu_t0 and time.monotonic()-gpu_t0>=7190):
+                if (c['cpu_s']+earlier['cpu_s']>=10790 or c['wall_s']+earlier['wall_s']>=9585
+                    or c['disk_bytes']+earlier['disk_bytes']>=6*2**30
+                    or gpu_t0 and time.monotonic()-gpu_t0+earlier['gpu_s']>=7190):
                     raise RuntimeError('budget stop '+str(c))
                 time.sleep(.5)
             if proc.returncode:raise RuntimeError(f'{args[1:3]} failed ({proc.returncode})')
@@ -124,7 +142,10 @@
         if (OUT/'gpu_error.json').is_file():receipt['gpu_error']=read(OUT/'gpu_error.json')
         raise
     finally:
-        receipt.update(costs());save(OUT/'complete.json',receipt)
+        receipt.update(costs())
+        receipt['cumulative']={k:receipt[k]+earlier[k] for k in ('cpu_s','wall_s','disk_bytes')}
+        receipt['cumulative']['gpu_s']=receipt['queue_gpu_lock_seconds']+earlier['gpu_s']
+        save(OUT/'complete.json',receipt)
     print(json.dumps(receipt,indent=2))
 
 if __name__=='__main__':
--- /dev/null	2026-12-17 21:36:39
+++ border_resize.py	2026-12-17 21:34:36
@@ -0,0 +1,43 @@
+"""Numerical fix only: preserve a legal box that rounded just past a resize border."""
+import torch
+from torchvision import tv_tensors
+from torchvision.transforms.v2 import Resize
+
+def repair_border(before, after):
+    assert before.format == after.format == tv_tensors.BoundingBoxFormat.XYXY
+    assert before.dtype == after.dtype == torch.float32 and before.shape == after.shape
+    a, b = before.as_subclass(torch.Tensor), after.as_subclass(torch.Tensor)
+    h0, w0 = before.canvas_size
+    h, w = after.canvas_size
+    before_max = a.new_tensor([w0, h0, w0, h0])
+    after_max = b.new_tensor([w, h, w, h])
+    a_legal = (torch.isfinite(a).all(dim=-1)
+               & ((a >= 0) & (a <= before_max)).all(dim=-1)
+               & (a[:, 2] > a[:, 0]) & (a[:, 3] > a[:, 1]))
+    upper_ulp = torch.nextafter(after_max, torch.full_like(after_max, float('inf')))
+    lower_ulp = torch.nextafter(torch.zeros_like(after_max), torch.full_like(after_max, -float('inf')))
+    f_hi = a_legal[:, None] & (a == before_max) & (b == upper_ulp)
+    f_lo = a_legal[:, None] & (a == 0) & (b == lower_ulp)
+    fixed = torch.where(f_hi, after_max, torch.where(f_lo, 0., b))
+    return tv_tensors.wrap(fixed, like=after)
+
+class BorderResize(torch.nn.Module):
+    def __init__(self, resize):
+        super().__init__()
+        assert isinstance(resize, Resize)
+        self.resize = resize
+
+    def forward(self, sample):
+        before = sample[1]['boxes']
+        moved = self.resize(sample)
+        new = dict(moved[1])
+        new['boxes'] = repair_border(before, new['boxes'])
+        return (moved[0], new, *moved[2:])
+
+def install(dataset):
+    transforms = dataset._transforms.transforms
+    indexes = [i for i, op in enumerate(transforms) if type(op).__name__ == 'Resize']
+    assert len(indexes) == 1
+    i = indexes[0]
+    assert type(transforms[i+1]).__name__ == 'SanitizeBoundingBoxes'
+    transforms[i] = BorderResize(transforms[i])
--- /dev/null	2026-12-17 21:36:39
+++ test_border_recovery.py	2026-12-17 21:35:24
@@ -0,0 +1,99 @@
+"""CPU only; replay the active training DataLoader without model / eval data."""
+import sys, os, resource, time
+from pathlib import Path
+from paired import ROOT, DENSE, SRC, CONFIG, setup_config, batches, one_update
+sys.path[:0]=[str(DENSE),str(SRC)]
+import torch
+from torchvision import tv_tensors
+from torchvision.transforms.v2.functional import sanitize_bounding_boxes
+from border_resize import install, BorderResize, repair_border
+torch.set_num_threads(1)
+
+def boxes(a,size):
+    return tv_tensors.BoundingBoxes(a,format='XYXY',canvas_size=size,dtype=torch.float32)
+
+def synth():
+    ub=torch.tensor([1280.])
+    u1=torch.nextafter(ub,torch.tensor(float('inf'))).item()
+    u2=torch.nextafter(torch.tensor(u1),torch.tensor(float('inf'))).item()
+    a=boxes([[0,0,624,885],[0,0,623,885],[-1,1,624,884],
+             [1,1,624,884],[3,4,10,20],[40,1,39,2]],(885,624))
+    b=boxes([[0,0,u1,u1],[0,0,u1,u1],[-1,1,u1,1279],
+             [1,1,u2,1279],[7,8,20,40],[80,1,79,2]],(1280,1280))
+    expect=b.as_subclass(torch.Tensor).clone()
+    expect[0]=torch.tensor([0.,0.,1280.,1280.])
+    got=repair_border(a,b)
+    expect[1,3]=1280.
+    assert torch.equal(got.as_subclass(torch.Tensor),expect)
+    n=boxes(torch.empty((0,4)),(1280,1280))
+    assert repair_border(n,n).shape==(0,4)
+    # Actual entry throws before touching CUDA, model, optimizer or forward.
+    try:
+        one_update(torch,None,None,None,None,None,0,
+                   (torch.zeros([1,3,16,16]),[dict(image_id=torch.tensor([1]),
+                                                 labels=torch.empty(0,dtype=torch.int64))]),16)
+    except FloatingPointError as e:
+        assert 'empty GT' in str(e) and 'image_id=1' in str(e)
+    else:
+        raise AssertionError('true empty GT must not be skipped')
+    print('SYNTH_TRUE_EMPTY_AND_NONELIGIBLE_PASS',flush=True)
+
+class ResizeWitness(BorderResize):
+    def forward(self, sample):
+        # One exact RGB resize. Capture uncorrected labels and corrected labels
+        # with the same canvas and immediately preceding randomized transforms.
+        old=sample[1]['boxes']
+        result=self.resize(sample)
+        raw=result[1]['boxes']
+        fixed=repair_border(old,raw)
+        _,r=sanitize_bounding_boxes(raw,min_size=1)
+        _,f=sanitize_bounding_boxes(fixed,min_size=1)
+        changed=~(raw==fixed).all(dim=1)
+        assert torch.equal(r[~changed],f[~changed]), 'changed ordinary survival'
+        assert not torch.any(r & ~f), 'lost original survivors'
+        ident=int(result[1]['image_id'].item())
+        xy = [
+             (before.tolist(),after.tolist(),new.tolist()) for before,after,new
+              in zip(old[changed],raw[changed],fixed[changed])
+        ] if ident==109 else None
+        t={**result[1], 'boxes':fixed,
+           'resize_witness':torch.tensor([len(raw),int(r.sum()),int(f.sum()),int(changed.sum())])}
+        if xy is not None: print('ID109_BORDER',raw.canvas_size,xy,flush=True)
+        return (result[0],t,*result[2:])
+
+def replay(side):
+    cfg=setup_config(CONFIG,side,'cpu',Path('/tmp'))
+    dl=cfg.train_dataloader
+    install(dl.dataset)
+    ts=dl.dataset._transforms.transforms
+    i=next(i for i,z in enumerate(ts) if isinstance(z,BorderResize))
+    ts[i]=ResizeWitness(ts[i].resize)
+    old=ROOT/'runs/research/ecdet-highres-fullimage-20261217a/result'
+    import json
+    reference=[json.loads(s)[1] for s in (old/f'{side}-updates.jsonl').read_text().splitlines()]
+    checks=[0]*4
+    it=iter(batches(torch,dl,0))
+    for s in range(156):
+        x,t=next(it); t=t[0]
+        image=int(t['image_id'].item())
+        if s<len(reference):assert image==reference[s]
+        assert x.shape==(1,3,side,side)
+        a,r,f,c=map(int,t['resize_witness'].tolist())
+        assert f==len(t['labels'])
+        checks=[p+q for p,q in zip(checks,(a,r,f,c))]
+        if s==155:
+            print('STEP156',side,image,[a,r,f,c], 'image_finite', bool(torch.isfinite(x).all()),flush=True)
+            assert image==109 and f==1 and torch.isfinite(x).all()
+            if side==1280: assert [a,r,f,c]==[1,0,1,1]
+        else:
+            assert f>0
+    del it
+    print('TRAIN_LOADER_PASS',side,156,'old_order_verified',len(reference),
+          'raw/uncorrected/corrected/changed rows',checks,flush=True)
+
+assert os.environ['CUDA_VISIBLE_DEVICES']==''
+synth()
+for side in (1280,1024):
+    replay(side)
+assert not torch.cuda.is_initialized()
+print('PASS_BORDER_RECOVERY_CPU_NO_CUDA',flush=True)

```
