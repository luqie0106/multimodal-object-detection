"""Verify/extract pinned official C4 assets. Downloads require explicit --download."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
COMMIT = '09d35d53d39ee3145a1e61e3a989b28b9468d1dd'
ARCHIVE_SHA = 'dd55f0a9f15cae0d72c0a65ac0a370ef652099b51fd52beba477c664c68223b5'
WEIGHT_SHA = 'f240a1128280eb6ce0fff911e8811a8dff669e18be25f5160db7b4263452277d'
CONFIG = 'configs/deim_dfine/object365/deim_hgnetv2_x_obj2coco_24e.yml'


def digest(path):
    h = sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def recipe(path):
    p = json.loads(Path(path).read_bytes())
    frozen = json.loads((ROOT / 'mmd_r39_c4.json').read_bytes())
    # Paths and batch admission are CLI concerns; the scientific recipe is frozen.
    if p != frozen or p['commit'] != COMMIT or p['source_archive_sha256'] != ARCHIVE_SHA or p['upstream_config'] != CONFIG or p['initialization']['sha256'] != WEIGHT_SHA:
        raise ValueError('Expected the frozen R39 C4 recipe')
    required = {'schema': 'mmd-r39-c4-v1', 'epochs': 100, 'imgsz': 1024,
                'training_images': 1400, 'validation_images': 600, 'amp': True,
                'warmup_epochs': 3, 'flat_epoch': 50, 'no_aug_epoch': 12,
                'learning_rate_reference_batch': 32, 'seed': 0, 'save_epochs': [25, 50, 75, 100],
                'validation_epochs': [25, 50, 75, 100], 'ema_decay': .9999, 'ema_warmups': 1000}
    if any(p.get(key) != value for key, value in required.items()) or p['initialization']['bytes'] != 252173726:
        raise ValueError('R39 scientific recipe differs from fixed Final100/R11 adaptation')
    return p


def source(archive, root, extract=False):
    if digest(archive) != ARCHIVE_SHA:
        raise ValueError('Official DEIM source archive SHA differs')
    prefix = f'DEIM-{COMMIT}/'
    hashes = {}
    with ZipFile(archive) as z:
        for item in z.infolist():
            if item.is_dir():
                continue
            if not item.filename.startswith(prefix) or '..' in item.filename.split('/') or '\\' in item.filename:
                raise ValueError('Unsafe source archive member')
            name = item.filename[len(prefix):]
            path, data = Path(root) / name, z.read(item)
            if not path.exists() and extract:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            if not path.is_file() or path.read_bytes() != data:
                raise ValueError('Official source differs: ' + str(path))
            hashes[name] = sha256(data).hexdigest()
    extras = [x.relative_to(root).as_posix() for x in Path(root).rglob('*') if x.is_file()
              and x.suffix in ('.py', '.yml', '.yaml') and x.relative_to(root).as_posix() not in hashes]
    if extras:
        raise ValueError('Unpinned source/config files: ' + str(extras))
    return hashes


def weight(path):
    if Path(path).stat().st_size != 252173726 or digest(path) != WEIGHT_SHA:
        raise ValueError('Expected exact official DEIM-D-FINE-X O365->COCO checkpoint')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive', type=Path, required=True)
    p.add_argument('--src', type=Path, required=True)
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--download', action='store_true')
    a = p.parse_args()
    spec = recipe(ROOT / 'mmd_r39_c4.json')
    if a.download:
        from r28_assets import acquire
        acquire(a.archive, spec['source_archive_url'], ARCHIVE_SHA)
        if not a.weights.exists():
            import gdown
            a.weights.parent.mkdir(parents=True, exist_ok=True)
            partial = a.weights.with_suffix('.download')
            if partial.exists():
                raise FileExistsError(partial)
            gdown.download(spec['initialization']['url'], str(partial), quiet=False)
            weight(partial)
            partial.replace(a.weights)
    hashes = source(a.archive, a.src, extract=True)
    weight(a.weights)
    print(json.dumps({'source_files': len(hashes), 'source_archive_sha256': ARCHIVE_SHA,
                      'weight_sha256': WEIGHT_SHA, 'config_sha256': hashes[CONFIG]}))


if __name__ == '__main__':
    main()
