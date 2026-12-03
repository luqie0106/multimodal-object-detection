"""Run bounded local CPU component admission with separate durable logs and honest scope."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from zipfile import ZipFile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    archive = args.source_root.with_suffix('.zip')
    expected = 'cb9ad7c72b25ab22388c30631ded5a2ffaf54e897bdd421777d3a482923e5a9e'
    if hashlib.sha256(archive.read_bytes()).hexdigest() != expected:
        raise ValueError('Pinned source archive differs')
    with ZipFile(archive) as z:
        prefix = args.source_root.name + '/'
        for entry in z.infolist():
            if not entry.is_dir() and (not entry.filename.startswith(prefix) or
                    (args.source_root/entry.filename[len(prefix):]).read_bytes() != z.read(entry)):
                raise ValueError('Pinned native source differs: ' + entry.filename)
    args.output.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, R38_SOURCE_ROOT=str(args.source_root.resolve()), CUDA_VISIBLE_DEVICES='-1',
        OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2', NUMEXPR_NUM_THREADS='2')
    command = [sys.executable, 'tests/test_r38_admission.py', '-v']
    start = time.monotonic()
    with (args.output/'stdout.log').open('wb') as stdout, (args.output/'stderr.log').open('wb') as stderr:
        result = subprocess.run(command, cwd=root, env=env, stdout=stdout, stderr=stderr, timeout=180)
    (args.output/'exit_code.txt').write_text(str(result.returncode)+'\n')
    def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
    import torch
    import torchvision
    source_files = ['engine/data/dataloader.py','engine/data/transforms/container.py',
        'engine/data/transforms/_transforms.py','engine/data/dataset/coco_dataset.py',
        'engine/optim/ema.py','engine/optim/lr_scheduler.py','engine/solver/det_engine.py']
    record = dict(passed=result.returncode == 0, exit_code=result.returncode,
        utc=datetime.now(timezone.utc).isoformat(), seconds=time.monotonic()-start, command=command,
        platform=platform.platform(), python=sys.version, torch=torch.__version__, torchvision=torchvision.__version__,
        threads=2, cuda_initialized=torch.cuda.is_initialized(), tests=12,
        source_archive_sha256=expected,
        scope='synthetic RGB and tiny model; actual torch loader/spawn workers, isolated unmodified native component bodies',
        official_source={name:sha(args.source_root/name) for name in source_files},
        sources={name:sha(root/name) for name in ['r38_runtime.py','r38_data.py','r38_cpu.py','r38_train.py','r38_export.py',
            'run_mmd_r38_windows.ps1','mmd_r38_c3.json','tests/test_r38_admission.py','r38_local_admission.py']},
        logs={name:sha(args.output/name) for name in ('stdout.log','stderr.log','exit_code.txt')},
        checks=['100 natural epochs: 1400 unique images, 1050 native +350 crops per epoch, 8750 per corner overall',
            'independent clipping oracle, subpixel rejection, empty windows and untouched source targets',
            'real DataLoader + exact native collator stage boundaries and byte-equal native-path output',
            'production crop Compose preprocessing, empty-target normalization and coordinate roundtrip',
            'native b2 MixUp receives distinct source image/classes; singleton minibatch rejected',
            'two spawned workers receive changing epoch schedule',
            'epoch3->4 uninterrupted/resumed tiny native-epoch outputs exactly equal including all host RNG, AdamW/EMA/scheduler/CPU scaler',
            '8+4 microbatch accumulation tail produces two EMA updates; FP32 moments'],
        limitations=['Mac runtime differs from pinned Windows runtime', 'real Train1400 RGB/COCO files absent locally',
            'native components AST-loaded to avoid unavailable unrelated model/COCO imports; no full package import claimed',
            'no full-X forward/backward or CUDA memory/speed test', 'Windows launcher parsing/execution pending coordinated CPU check'])
    (args.output/'summary.json').write_text(json.dumps(record, indent=2)+'\n')
    print(json.dumps({'passed':record['passed'],'exit_code':result.returncode,'output':str(args.output)}))
    raise SystemExit(result.returncode)


if __name__ == '__main__':
    main()
