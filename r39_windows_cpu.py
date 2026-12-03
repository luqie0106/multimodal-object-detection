"""One bounded CPU-only Windows loader acceptance; unrelated to training launch.

Supervisor imports standard library only. Child is BelowNormal before torch
import, CUDA-hidden, one intra/inter-op thread, workers0, no model construction.
All workload output goes directly to separate logs; final code is persisted.
"""
import argparse
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import subprocess
import sys
import time


class MemoryStatus(ctypes.Structure):
    _fields_ = [('length', wintypes.DWORD), ('load', wintypes.DWORD),
                ('total', ctypes.c_ulonglong), ('available', ctypes.c_ulonglong),
                ('total_page', ctypes.c_ulonglong), ('available_page', ctypes.c_ulonglong),
                ('total_virtual', ctypes.c_ulonglong), ('available_virtual', ctypes.c_ulonglong),
                ('available_extended', ctypes.c_ulonglong)]


class ProcessMemory(ctypes.Structure):
    _fields_ = [('cb', wintypes.DWORD), ('faults', wintypes.DWORD),
                ('peak_working', ctypes.c_size_t), ('working', ctypes.c_size_t),
                ('peak_paged', ctypes.c_size_t), ('paged', ctypes.c_size_t),
                ('peak_nonpaged', ctypes.c_size_t), ('nonpaged', ctypes.c_size_t),
                ('pagefile', ctypes.c_size_t), ('peak_pagefile', ctypes.c_size_t)]


def available():
    status = MemoryStatus()
    status.length = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise ctypes.WinError()
    return status.available / 2**20


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--job', type=Path, required=True)
    p.add_argument('--child', action='store_true')
    a = p.parse_args()
    if os.name != 'nt':
        raise RuntimeError('This bounded acceptance helper is Windows-only')
    a.job.mkdir(parents=True, exist_ok=True)
    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    if not kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x00004000):
        raise ctypes.WinError()
    os.environ.update(CUDA_VISIBLE_DEVICES='-1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                      OPENBLAS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
    if a.child:
        (a.job/'actual-child-pid.txt').write_text(str(os.getpid()))
        deadline = time.monotonic()+20
        while not (a.job/'monitor-ready.txt').exists():
            if time.monotonic() > deadline:
                raise RuntimeError('Independent monitor handshake timed out before torch import')
            time.sleep(.02)
        sys.path.insert(0, str(a.root))
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        import r39_assets
        src = a.job / 'source/DEIM'
        r39_assets.source(a.job/'source.zip', src, extract=True)
        # Only runtime + loader; no need to transfer the252MB initialization again.
        import r39_c4
        r39_c4.ROOT = a.root  # frozen split lives in the existing repository; new code stays isolated
        args = argparse.Namespace(src=src, archive=a.job/'source.zip', threads=1, device='cpu',
            config=Path(__file__).with_name('mmd_r39_c4.json'), images=a.root/'datasets/Train2000/visible',
            train_ann=a.root/'runs/data/mmd-r11-coco/train.json', val_ann=a.root/'runs/data/mmd-r11-coco/val.json',
            batch_size=1, accumulate=16, workers=0, run=a.job/'loader', output=a.job/'loader')
        p = r39_c4.plan(args)
        runtime = r39_c4.runtime(args)
        data = r39_c4.data_identity(args, hash_images=False)
        args.output.mkdir(parents=True, exist_ok=False)
        cfg = r39_c4.configuration(args, p, args.output)
        from r39_runtime import configure_workers
        configure_workers(cfg)
        torch.manual_seed(0)
        rows = []
        for epoch, loader in ((None,cfg.val_dataloader),(4,cfg.train_dataloader),(50,cfg.train_dataloader),(88,cfg.train_dataloader)):
            if epoch is not None:
                loader.set_epoch(epoch)
            images, targets = next(iter(loader))
            assert images.shape == (1,3,1024,1024) and torch.isfinite(images).all()
            assert images.min() >= 0 and images.max() <= 1
            for t in targets:
                assert torch.isfinite(t['boxes']).all() and t['boxes'].shape == (len(t['labels']),4)
                assert not t['labels'].numel() or (t['labels'].min() >= 0 and t['labels'].max() < 12)
                assert epoch is None or not t['boxes'].numel() or (t['boxes'].min() >= 0 and t['boxes'].max() <= 1)
            rows.append({'epoch_index':epoch,'shape':list(images.shape),'target_counts':[len(t['labels']) for t in targets],
                         'mosaic_samples':sum(t['image_id'].numel()>1 for t in targets),
                         'mixup_samples':sum('mixup' in t for t in targets)})
        assert cfg._model is None and not torch.cuda.is_initialized()
        r39_c4.write_json(a.job/'loader-result.json', {'passed':True,'runtime':runtime,'batches':rows,
            'scope':'4 actual official COCO loader batches; no model construction/forward',
            'data':data,'cuda_initialized':False,'threads':torch.get_num_threads(),
            'interop_threads':torch.get_num_interop_threads(),'priority':'BelowNormal',
            'source_sha256':{n:r39_assets.digest(Path(__file__).with_name(n)) for n in
              ('r39_c4.py','r39_runtime.py','r39_assets.py','r39_windows_cpu.py','mmd_r39_c4.json')}})
        return
    if available() < 4608:
        (a.job/'exit_code.txt').write_text('76\n')
        (a.job/'monitor.json').write_text(json.dumps({'launched':False,'reason':'initial available RAM below4608MiB','available_mib':available()}))
        return
    with (a.job/'stdout.log').open('wb') as out, (a.job/'stderr.log').open('wb') as err:
        child = subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--root',str(a.root),'--job',str(a.job),'--child'],
                                 stdout=out,stderr=err,cwd=a.job,creationflags=0x00004000)
        deadline = time.monotonic()+20
        while not (a.job/'actual-child-pid.txt').exists() and child.poll() is None and time.monotonic() < deadline:
            time.sleep(.02)
        if not (a.job/'actual-child-pid.txt').exists():
            child.kill(); child.wait()
            raise RuntimeError('No actual child PID')
        actual_pid = int((a.job/'actual-child-pid.txt').read_text())
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.OpenProcess.argtypes = [wintypes.DWORD,wintypes.BOOL,wintypes.DWORD]
        handle = kernel.OpenProcess(0x0400|0x0010|0x0001, False, actual_pid)
        if not handle:
            child.kill(); child.wait()
            raise ctypes.WinError()
        ctypes.windll.psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(ProcessMemory), wintypes.DWORD]
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel.TerminateProcess.argtypes = [wintypes.HANDLE,wintypes.UINT]
        (a.job/'monitor-ready.txt').write_text(str(actual_pid))
        peak, minimum, reason, start = 0., available(), None, time.monotonic()
        try:
            while child.poll() is None:
                mem = ProcessMemory(); mem.cb = ctypes.sizeof(mem)
                ok = ctypes.windll.psapi.GetProcessMemoryInfo(handle,ctypes.byref(mem),mem.cb)
                free = available(); minimum = min(minimum,free)
                peak = max(peak,mem.working/2**20)
                if not ok or peak > 2048 or free < 2048 or time.monotonic()-start > 300:
                    reason = 'monitor failure/RSS>2048MiB/free<2048MiB/time>300s'
                    kernel.TerminateProcess(handle,77)
                    break
                time.sleep(.1)
            rc = child.wait()
        finally:
            kernel.CloseHandle(handle)
    (a.job/'exit_code.txt').write_text(str(rc)+'\n')
    (a.job/'monitor.json').write_text(json.dumps({'launched':True,'exit_code':rc,'actual_python_pid':actual_pid,'peak_observed_rss_mib':peak,
        'minimum_available_mib':minimum,'seconds':time.monotonic()-start,'termination_reason':reason},indent=2))


if __name__ == '__main__':
    main()
