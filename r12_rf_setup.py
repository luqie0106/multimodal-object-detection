"""Windows RF environment: hard-link only Torch payloads; independent dependency metadata."""
import argparse
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.request

from r11_deim_setup import PYPI_INDEX, verify_torch
from r11_deim import ROOT, write_json
from r4b_collect_candidates import digest

ENV = ROOT / '.r12-envs/rfdetr'
DEIM = ROOT / '.r11-envs/deim'


def run(argv):
    subprocess.run(list(map(str, argv)), check=True)


def payload_plan(site):
    """Use wheel RECORDs, excluding scripts/metadata/bytecode; no package manager abstraction."""
    result = []
    for name in ('torch', 'torchvision'):
        candidates = list(site.glob(name + '-*.dist-info'))
        if len(candidates) != 1: raise ValueError('Expected exactly one installed distribution: ' + name)
        dist = metadata.Distribution.at(candidates[0])
        for entry in dist.files:
            rel = Path(str(entry))
            if rel.parts[0] == '..' or rel.suffix == '.pyc' or '__pycache__' in rel.parts:
                continue
            source = site / rel
            if source.is_file(): result.append((rel, source, '.dist-info' in rel.parts[0]))
    return result


def share_payloads(site, target):
    plan = payload_plan(site)
    linked = copied = 0
    for rel, source, is_metadata in plan:
        dest = target / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            if is_metadata:
                if digest(source) != digest(dest): raise ValueError('Shared metadata changed: ' + str(rel))
            elif not os.path.samefile(source, dest):
                raise ValueError('Existing RF Torch payload is not the registered hard link: ' + str(rel))
        elif is_metadata:
            shutil.copy2(source, dest)
        else:
            # Fails explicitly across volumes/unsupported filesystems; never silently copies GBs.
            os.link(source, dest)
        if is_metadata: copied += source.stat().st_size
        else: linked += source.stat().st_size
    return {'shared_logical_bytes': linked, 'new_metadata_bytes': copied,
            'payload_files': sum(not m for _, _, m in plan),
            'method': 'NTFS same-volume hard links; independent dist-info; no DEIM mutations',
            'risk': 'In-place file edits affect both names; pip reinstall/upgrade of torch is prohibited. Unlinking a hard link does not remove DEIM data.'}


def allocated_bytes(path):
    """Windows allocated/compressed file bytes, excluding shared Torch in the caller."""
    import ctypes
    from ctypes import wintypes
    high = wintypes.DWORD()
    api = ctypes.WinDLL('kernel32', use_last_error=True).GetCompressedFileSizeW
    api.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(wintypes.DWORD)]
    api.restype = wintypes.DWORD
    ctypes.set_last_error(0)
    low = api(str(path), ctypes.byref(high))
    if low == 0xffffffff and ctypes.get_last_error(): raise ctypes.WinError(ctypes.get_last_error())
    return (high.value << 32) + low


def reject_torch_mutation(report):
    for item in report.get('install', []):
        if item['metadata']['name'].lower().replace('_', '-') in ('torch', 'torchvision'):
            raise ValueError('pip plan would mutate shared Torch; refusing install')


def setup():
    if os.name != 'nt': raise RuntimeError('Windows-only manual CPU deployment')
    deim_py = DEIM / 'Scripts/python.exe'
    verify_torch(deim_py)
    free_before = shutil.disk_usage(DEIM).free
    ENV.parent.mkdir(parents=True, exist_ok=True)
    py = ENV / 'Scripts/python.exe'
    if not py.exists():
        # Preserve Python 3.10 ABI, independent site-packages (no system-site-packages).
        run([deim_py, '-m', 'venv', ENV])
    if py.resolve() == deim_py.resolve(): raise ValueError('RF and DEIM interpreters must differ')
    site = DEIM / 'Lib/site-packages'; target = ENV / 'Lib/site-packages'
    usage = share_payloads(site, target)
    constraints = ENV / 'constraints.txt'
    constraints.write_text('torch==2.7.1+cu128\ntorchvision==0.22.1+cu128\nnumpy==2.2.6\n')
    report = ENV / 'pip-plan.json'
    args = [py, '-m', 'pip', 'install', '--index-url', PYPI_INDEX,
            '--only-binary=:all:', '-c', constraints, 'rfdetr[train]==1.12.1']
    run([*args, '--dry-run', '--report', report])
    reject_torch_mutation(json.loads(report.read_bytes()))
    # Install the resolved exact wheel URLs/hashes from that plan. --no-deps prevents a second resolve.
    lock = ENV / 'resolved-wheels.txt'
    lines = []
    for item in json.loads(report.read_bytes()).get('install', []):
        info = item['download_info']; url = info['url']
        if not url.endswith('.whl'): raise ValueError('Only wheels are allowed; Windows Git/build dependency rejected')
        lines.append(url + ' --hash=sha256:' + info['archive_info']['hashes']['sha256'])
    lock.write_text('\n'.join(lines)+'\n')
    if lines: run([py, '-m', 'pip', 'install', '--no-deps', '--require-hashes', '-r', lock])
    run([py, '-m', 'pip', 'check'])
    versions = verify_torch(py)
    # Check all shared payloads remain hard links following installation; no CUDA calls.
    if share_payloads(site, target) != usage: raise ValueError('Shared Torch identity changed during setup')
    freeze = subprocess.check_output([str(py), '-m', 'pip', 'freeze'], text=True)
    (ENV / 'pip-freeze.txt').write_bytes(freeze.encode())
    shared_paths = {target / rel for rel, _, is_meta in payload_plan(site) if not is_meta}
    new_files = [p for p in ENV.rglob('*') if p.is_file() and p not in shared_paths]
    write_json(ENV / 'environment.json', {'versions': versions, 'sharing': usage,
        'freeze_sha256': digest(ENV / 'pip-freeze.txt'), 'dependency_index': PYPI_INDEX,
        'free_disk_bytes_after': shutil.disk_usage(ENV).free,
        'free_disk_bytes_before': free_before,
        'new_environment_logical_bytes': sum(p.stat().st_size for p in new_files),
        'new_environment_allocated_bytes': sum(allocated_bytes(p) for p in new_files),
        'allocation_note': 'Shared Torch payload allocation is counted once at donor; filesystem directory/MFT and pip caches excluded. Concurrent RT writes can change volume free space.',
        'CUDA_initialized': False})
    run([py, ROOT / 'r12_rfdetr.py', 'environment'])
    print(json.dumps(usage))


def weights():
    plan = json.loads((ROOT / 'mmd_r12_rfdetr.json').read_bytes())
    root = ROOT / 'weights/pretrained/rfdetr'; root.mkdir(parents=True, exist_ok=True)
    entries = {}
    for model, spec in plan['weights'].items():
        path = root / spec['filename']
        if not path.exists():
            temporary = path.with_suffix('.download')
            if temporary.exists(): raise FileExistsError('Preserve/review interrupted download: ' + str(temporary))
            urllib.request.urlretrieve(spec['url'], temporary)
            if hashlib.md5(temporary.read_bytes()).hexdigest() != spec['md5']:
                raise ValueError('Official RF weight MD5 differs: ' + model)
            temporary.rename(path)
        if hashlib.md5(path.read_bytes()).hexdigest() != spec['md5']:
            raise ValueError('Existing RF weight MD5 differs: ' + model)
        local = root / 'local_weights.json'
        if local.exists():
            supplied = json.loads(local.read_bytes())
            record = supplied['weights'][model]
            if (supplied['commit'] != plan['source_commit'] or record['url'] != spec['url']
                    or record['path'] != path.relative_to(ROOT).as_posix() or record['sha256'] != digest(path)):
                raise ValueError('RF Mac/Windows local weight source or SHA256 differs: ' + model)
        entries[model] = {**spec, 'path': path.relative_to(ROOT).as_posix(), 'sha256': digest(path)}
    write_json(root / 'registry.json', {'package': plan['package'], 'weights': entries,
        'lineage': plan['pretraining']})
    print('RF official pretrained weights ready; compliance remains a separate formal gate')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('setup', 'weights'))
    a = p.parse_args()
    (setup if a.mode == 'setup' else weights)()
