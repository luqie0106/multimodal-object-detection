"""Explicit Windows-only isolated DEIM setup, run manually in a background job.

Reuse the manually deployed DEIM interpreter. Finalize performs no installation
or downloads. Does not initialize CUDA or start training.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from r4b_collect_candidates import digest
from r11_deim import ROOT, RECIPE, UPSTREAM, REGISTRY, write_json

ENV = ROOT / '.r11-envs/deim'
PYPI_INDEX = 'https://pypi.tuna.tsinghua.edu.cn/simple'
SOURCE_COMMIT = '09d35d53d39ee3145a1e61e3a989b28b9468d1dd'
SOURCE_SHA256 = 'dd55f0a9f15cae0d72c0a65ac0a370ef652099b51fd52beba477c664c68223b5'


def prepare_source(plan):
    if plan['commit'] != SOURCE_COMMIT:
        raise ValueError('Recipe commit differs from the registered source ZIP')
    archive = ROOT / f'DEIM-{SOURCE_COMMIT}.zip'
    if digest(archive) != SOURCE_SHA256:
        raise ValueError('Local official DEIM ZIP SHA256 differs')
    prefix = f'DEIM-{SOURCE_COMMIT}/'
    with ZipFile(archive) as source:
        files = [item for item in source.infolist() if not item.is_dir()]
        if not files or any(not item.filename.startswith(prefix) or
                '..' in item.filename.split('/') or '\\' in item.filename for item in files):
            raise ValueError('Unexpected official DEIM ZIP layout')
        if UPSTREAM.exists():
            # Reuse only byte-identical official files; never overwrite a partial/modified tree.
            for item in files:
                path = UPSTREAM / item.filename[len(prefix):]
                if not path.is_file() or path.read_bytes() != source.read(item):
                    raise ValueError('Existing DEIM source differs: ' + str(path))
        else:
            UPSTREAM.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(prefix='deim-source-', dir=UPSTREAM.parent) as temporary:
                source.extractall(temporary)
                (Path(temporary) / prefix.rstrip('/')).rename(UPSTREAM)
    return {'commit': SOURCE_COMMIT, 'archive': archive.name, 'sha256': SOURCE_SHA256}


def command(argv):
    subprocess.run(list(map(str, argv)), check=True)


def verify_torch(py):
    """CPU-only import/version boundary; never repair an existing wrong environment."""
    raw = subprocess.check_output([str(py), '-c',
        'import json,torch,torchvision;print(json.dumps({"torch":torch.__version__,'
        '"torchvision":torchvision.__version__,"cuda_build":torch.version.cuda}))'], text=True)
    versions = json.loads(raw)
    if versions != {'torch': '2.7.1+cu128', 'torchvision': '0.22.1+cu128', 'cuda_build': '12.8'}:
        raise ValueError('DEIM Torch version contract differs: ' + raw.strip())
    return versions


def dependencies():
    lines = (UPSTREAM / 'requirements.txt').read_text(encoding='utf-8').splitlines()
    return [s for s in lines if s.strip() and not s.startswith(('torch', 'transformers'))] + [
        'transformers==4.51.3', 'Pillow', 'numpy<2.3', 'gdown==5.2.0', 'ensemble-boxes==1.0.9']


def check_dependencies(output):
    from importlib.metadata import version
    from packaging.requirements import Requirement
    resolved = {}
    for line in dependencies():
        requirement = Requirement(line)
        if requirement.marker and not requirement.marker.evaluate(): continue
        installed = version(requirement.name)
        if requirement.specifier and installed not in requirement.specifier:
            raise ValueError('DEIM dependency contract differs: ' + line + ' installed=' + installed)
        resolved[requirement.name] = installed
    write_json(output, resolved)


def setup(output):
    if os.name != 'nt':
        raise RuntimeError('This setup targets Windows; do not install DEIM into the Mac or existing fusion env')
    output.mkdir(parents=True, exist_ok=False)
    plan = json.loads(RECIPE.read_bytes())
    source = prepare_source(plan)
    commit = source['commit']
    write_json(output / 'source.json', source)
    py = ENV / 'Scripts/python.exe'
    if not py.exists():
        raise FileNotFoundError('Expected the manually deployed DEIM environment: ' + str(py))
    if py.resolve() == Path(sys.executable).resolve():
        raise ValueError('Independent environment must not be the fusion interpreter')
    constraints = output / 'constraints.txt'
    constraints.write_text('torch==2.7.1+cu128\ntorchvision==0.22.1+cu128\n')
    verify_torch(py)
    # Pin the already proven Torch/CUDA pair; retain the official remaining requirements.
    requirements = output / 'requirements.txt'
    requirements.write_text('\n'.join(dependencies())+'\n', encoding='utf-8')
    command([py, '-m', 'pip', 'install', '--index-url', PYPI_INDEX, '-c', constraints, '-r', requirements])
    command([py, '-m', 'pip', 'check'])
    versions = verify_torch(py)
    freeze = subprocess.check_output([str(py), '-m', 'pip', 'freeze'], text=True)
    (output / 'pip-freeze.txt').write_text(freeze)
    # Run artifact download under the isolated environment, with its gdown/torch.
    command([py, Path(__file__).resolve(), 'weights', '--output', output / 'weights-ready.json'])
    write_json(output / 'environment.json', {'schema': 'r11-deim-environment-v1', 'python': str(py),
        'upstream_commit': commit, 'versions': versions, 'recipe_sha256': digest(RECIPE),
        'dependency_index': PYPI_INDEX,
        'requirements_sha256': digest(requirements), 'freeze_sha256': digest(output / 'pip-freeze.txt'),
        'fusion_modified': False, 'CUDA_smoke': 'not_run'})
    print('Isolated DEIM environment and registered official weights ready:', output, flush=True)


def download_weights(output, local_only=False):
    import torch
    plan = json.loads(RECIPE.read_bytes())
    registry = json.loads(REGISTRY.read_bytes()) if REGISTRY.is_file() else {'commit': plan['commit'], 'weights': {}}
    if registry['commit'] != plan['commit']: raise ValueError('Existing weight registry belongs to another source version')
    REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    for scale, url in plan['weights'].items():
        path = REGISTRY.parent / f'deim_{scale.lower()}_coco.pth'
        if scale in registry['weights']:
            entry = registry['weights'][scale]
            if entry['url'] != url or digest(path) != entry['sha256']:
                raise ValueError('Existing official initialization changed: ' + scale)
            continue
        if path.exists():
            supplied = json.loads((REGISTRY.parent / 'local_weights.json').read_bytes())
            entry = supplied['weights'][scale]
            if (supplied['commit'] != plan['commit'] or entry['url'] != url
                    or entry['path'] != path.relative_to(ROOT).as_posix() or digest(path) != entry['sha256']):
                raise ValueError('Mac/Windows local pretrained source or SHA256 differs: ' + scale)
            artifact = path
        else:
            if local_only: raise FileNotFoundError('Transfer the registered official checkpoint first: ' + str(path))
            import gdown
            artifact = path.with_suffix('.download')
            if artifact.exists(): raise FileExistsError('Preserve/remove failed download before retry: ' + str(artifact))
            gdown.download(url, str(artifact), quiet=False)
        ckpt = torch.load(artifact, map_location='cpu', weights_only=False)
        state = ckpt['ema']['module'] if 'ema' in ckpt else ckpt['model']
        heads = [v for k, v in state.items() if 'dec_score_head' in k and k.endswith('.weight')]
        if not heads or any(v.shape[0] != 80 for v in heads):
            raise ValueError('Official artifact is not an 80-class DEIM-D-FINE checkpoint: ' + scale)
        if artifact != path: artifact.replace(path)
        registry['weights'][scale] = {'url': url, 'sha256': digest(path),
            'path': path.relative_to(ROOT).as_posix(), 'initialization': 'official DEIM-D-FINE COCO-80 checkpoint',
            'source_commit': plan['commit']}
        write_json(REGISTRY, registry)
    write_json(output, registry)


def finalize(output):
    """Finish an installed environment offline; no pip install, downloads, or CUDA calls."""
    output.mkdir(parents=True, exist_ok=False)
    plan = json.loads(RECIPE.read_bytes())
    source = prepare_source(plan)
    py = ENV / 'Scripts/python.exe'
    versions = verify_torch(py)
    command([py, '-m', 'pip', 'check'])
    command([py, Path(__file__).resolve(), 'dependencies', '--output', output / 'dependencies.json'])
    command([py, Path(__file__).resolve(), 'weights-local', '--output', output / 'weights-ready.json'])
    freeze = subprocess.check_output([str(py), '-m', 'pip', 'freeze'], text=True)
    (output / 'pip-freeze.txt').write_bytes(freeze.encode())
    write_json(output / 'source.json', source)
    write_json(output / 'environment.json', {'schema': 'r11-deim-environment-v1',
        'python': str(py), 'versions': versions, 'upstream_commit': plan['commit'],
        'recipe_sha256': digest(RECIPE), 'freeze_sha256': digest(output / 'pip-freeze.txt'),
        'weight_registry_sha256': digest(REGISTRY), 'deployment': 'offline-finalize-existing-env',
        'fusion_modified': False, 'CUDA_smoke': 'not_run'})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('setup', 'weights', 'weights-local', 'finalize', 'dependencies'))
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.mode == 'setup': setup(a.output)
    elif a.mode == 'finalize': finalize(a.output)
    elif a.mode == 'dependencies': check_dependencies(a.output)
    else: download_weights(a.output, local_only=a.mode == 'weights-local')
