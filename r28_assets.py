"""Acquire hash-pinned R28 model assets; no dataset or accelerator operations."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
from urllib.request import Request, urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent


def digest(path):
    h = sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def acquire(path, url, expected, size=None):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(path.suffix + '.partial')
        with urlopen(Request(url, headers={'User-Agent': 'MMD-R28'}), timeout=120) as src, partial.open('wb') as dst:
            shutil.copyfileobj(src, dst, 1024 * 1024)
        if digest(partial) != expected or (size is not None and partial.stat().st_size != size):
            raise ValueError('Downloaded asset identity differs: ' + str(path))
        partial.replace(path)
    if digest(path) != expected or (size is not None and path.stat().st_size != size):
        raise ValueError('Existing asset identity differs: ' + str(path))
    return {'path': str(path), 'bytes': path.stat().st_size, 'sha256': expected, 'url': url}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'mmd_r28_deimv2_x.json')
    a = parser.parse_args()
    p = json.loads(a.config.read_bytes())
    archive = ROOT / p['source_archive']
    records = [acquire(archive, p['source_archive_url'], p['source_archive_sha256'])]
    prefix = 'DEIMv2-' + p['commit'] + '/'
    root = ROOT / p['source_root']
    with ZipFile(archive) as z:
        for item in z.infolist():
            if item.is_dir():
                continue
            if not item.filename.startswith(prefix) or '..' in item.filename.split('/') or '\\' in item.filename:
                raise ValueError('Unexpected ZIP member')
            dest = root / item.filename[len(prefix):]
            payload = z.read(item)
            if dest.exists():
                if dest.read_bytes() != payload:
                    raise ValueError('Existing official source differs: ' + str(dest))
            else:
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(payload)
    w = p['initialization']
    records.append(acquire(ROOT / w['path'], w['url'], w['sha256'], w['bytes']))
    output = ROOT / 'runs/ops/r28-preparation'
    output.mkdir(parents=True, exist_ok=True)
    (output / 'assets.json').write_text(json.dumps({'assets': records}, indent=2), encoding='utf-8')
    print(json.dumps({'verified_assets': len(records), 'report': str(output / 'assets.json')}))


if __name__ == '__main__':
    main()
