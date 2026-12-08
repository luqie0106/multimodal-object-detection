"""CPU-only acquisition and installation into the new R18 environment."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import urllib.request
import urllib.parse
import re
import zipfile

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'runs/ops/r18-preparation/setup'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()


def download(url, path):
    if not path.exists():
        temp = path.with_suffix('.partial')
        with urllib.request.urlopen(url, timeout=120) as r, temp.open('wb') as f:
            while b := r.read(1024*1024): f.write(b)
        temp.replace(path)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((ROOT / 'mmd_r18_cascade.json').read_bytes())
    source = ROOT / 'external/mmdetection-r18'
    archive = OUT / 'mmdetection.zip'
    url = 'https://codeload.github.com/open-mmlab/mmdetection/zip/' + cfg['commit']
    download(url, archive)
    if not source.exists():
        with zipfile.ZipFile(archive) as z:
            z.extractall(OUT)
        source.parent.mkdir(exist_ok=True)
        (OUT / ('mmdetection-' + cfg['commit'])).rename(source)
    weights = ROOT / 'weights/pretrained/cascade'
    weights.mkdir(parents=True, exist_ok=True)
    checkpoint = weights / Path(cfg['weight_url']).name
    download(cfg['weight_url'], checkpoint)
    digest = sha(checkpoint)
    if not digest.startswith(cfg['weight_hash_prefix']):
        raise ValueError('Official published weight SHA prefix differs')
    py = ROOT / '.r18-envs/cascade/Scripts/python.exe'
    if not py.exists():
        subprocess.run([sys.executable, '-m', 'venv', str(py.parents[1])], check=True)
    def pip(*args):
        subprocess.run([str(py), '-m', 'pip', '--disable-pip-version-check', *args], check=True)
    pip('install', '--index-url', 'https://pypi.tuna.tsinghua.edu.cn/simple',
        'pip==25.3', 'setuptools==80.9.0', 'wheel==0.45.1', 'filelock',
        'typing_extensions>=4.10', 'sympy==1.14.0', 'networkx', 'jinja2', 'fsspec',
        'numpy==1.26.4', 'pillow')
    wheel_records=[]
    wheels=[]
    for package,version in [('torch','2.7.1+cu128'),('torchvision','0.22.1+cu128')]:
        filename=f'{package}-{version}-cp310-cp310-win_amd64.whl'
        local=ROOT/filename
        page_url=f'https://download.pytorch.org/whl/cu128/{package}/'
        page=urllib.request.urlopen(page_url,timeout=120).read().decode()
        matches=[href for href in re.findall(r'href="([^"]+)"',page)
                 if urllib.parse.unquote(href.split('#')[0].split('/')[-1])==filename]
        if len(matches)!=1:raise ValueError('Unable to identify exact official wheel hash: '+filename)
        expected=matches[0].split('#sha256=')[-1]
        if not re.fullmatch('[0-9a-f]{64}',expected):raise ValueError('Missing official wheel SHA')
        download(urllib.parse.urljoin(page_url,matches[0].split('#')[0]),local)
        if sha(local)!=expected:raise ValueError('Local wheel differs from official published SHA: '+filename)
        with zipfile.ZipFile(local) as z:
            wheel=z.read(next(n for n in z.namelist() if n.endswith('.dist-info/WHEEL'))).decode()
            if 'Tag: cp310-cp310-win_amd64' not in wheel:raise ValueError('Wheel ABI differs')
        wheels.append(str(local));wheel_records.append({'path':str(local),'sha256':expected,'official_index':page_url,'abi':'cp310-cp310-win_amd64'})
    pip('install', '--no-deps', '--no-index', *wheels)
    (OUT/'local-wheel-reuse.json').write_text(json.dumps(wheel_records,indent=2))
    pip('install', '--index-url', 'https://pypi.tuna.tsinghua.edu.cn/simple',
        'numpy==1.26.4', 'mmengine==0.10.7', 'mmcv-lite==2.1.0', 'pycocotools==2.0.11',
        'scipy==1.15.3', 'shapely==2.1.2', 'terminaltables==3.1.10', 'psutil==7.1.3',
        'ensemble-boxes==1.0.9', 'tqdm==4.67.1')
    pip('install', '--no-deps', '--no-build-isolation', '-e', str(source))
    packages = subprocess.check_output([str(py), '-m', 'pip', 'freeze'], text=True)
    (OUT / 'pip-freeze.txt').write_text(packages)
    record = {'source': cfg['source'], 'commit': cfg['commit'], 'archive_url': url,
              'archive_sha256': sha(archive), 'license': 'Apache-2.0',
              'license_sha256': sha(source / 'LICENSE'), 'weight_url': cfg['weight_url'],
              'weight_path': str(checkpoint), 'weight_sha256': digest,
              'weight_published_hash_prefix_verified': True,
              'initialization': cfg['initialization'],
              'competition_basis': 'User R18 permits official public COCO initialization; no external task training data',
              'python': str(py), 'cuda_tasks_executed': False}
    (OUT / 'registry.json').write_text(json.dumps(record, indent=2))


if __name__ == '__main__':
    if os.name == 'nt':
        from r17_astra_cpu import constrain
        constrain()
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[k] = '1'
    main()
