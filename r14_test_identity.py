"""Pinned Test1000 identity for the V09 production path; no dataset discovery."""
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
IDENTITY_SHA256 = '247dc78ba0ae15b9653ab25dec60cef3ef8b2efdd58acbc272852609dd971931'
V08 = Path('runs/val/mmd-r13-v08-jobs/job-20261128-202110/V08')
V09_PROJECT_SHA256 = '4cd37ac51a1c34590ccaf73221a7bfbcc170975a9dd79eff601a5a8a92bee1f0'


def digest(path):
    h = sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load(path, dataset):
    raw = Path(path).read_bytes()
    if sha256(raw).hexdigest() != IDENTITY_SHA256:
        raise ValueError('Test1000 sealed identity SHA256 differs')
    record = json.loads(raw)
    ids, files = record['official_visible_ids'], record['files']
    if (record['schema'] != 'mmd-test1000-identity-v1' or record['images_per_modality'] != 1000
            or len(ids) != 1000 or ids != sorted(set(ids))
            or len({PurePosixPath(n).stem.casefold() for n in ids}) != 1000
            or sha256(''.join(n + '\n' for n in ids).encode()).hexdigest() != record['image_list_sha256']):
        raise ValueError('Invalid sealed official Test1000 IDs')
    wanted = {folder + '/' + PurePosixPath(n).name
              for folder in ('visible', 'infrared', 'depth') for n in ids}
    if (len(files) != 3000 or set(files) != wanted
            or any(len(PurePosixPath(n).parts) != 2 or not n.startswith('visible/') for n in ids)):
        raise ValueError('Invalid three-modality identity coverage')
    dataset = Path(dataset)
    actual = {p.relative_to(dataset).as_posix()
              for folder in ('visible', 'infrared', 'depth')
              for p in (dataset / folder).rglob('*') if p.is_file()}
    if actual != wanted:
        raise ValueError('Extracted Test1000 file set differs')
    for name, item in files.items():
        p = dataset / name
        if p.is_symlink() or p.stat().st_size != item['bytes']:
            raise ValueError('Extracted Test1000 size/link differs: ' + name)
    return record


def verify_payloads(record, dataset):
    for name, item in record['files'].items():
        if digest(Path(dataset) / name) != item['sha256']:
            raise ValueError('Extracted Test1000 payload SHA256 differs: ' + name)
    return len(record['files'])


def historical_f3_sha(record):
    """Bind old candidate runtime to verified historical source, not changed code."""
    package = ROOT / V08 / 'project_version.zip'
    if digest(package) != record['historical']['v08_project_sha256']:
        raise ValueError('Historical V08 package SHA256 differs')
    with ZipFile(package) as archive:
        prefix = archive.namelist()[0].split('/')[0]
        ids = archive.read(prefix + '/test_ids.json')
        manifest_bytes = archive.read(prefix + '/submission_manifest.json')
        source = archive.read(prefix + '/r8_f3.py')
    manifest = json.loads(manifest_bytes)
    source_sha = sha256(source).hexdigest()
    if (sha256(ids).hexdigest() != record['test_ids_sha256']
            or json.loads(ids) != record['official_visible_ids']
            or sha256(manifest_bytes).hexdigest() != record['historical']['v08_manifest_sha256']
            or source_sha != record['historical']['f3_source_sha256']
            or source_sha != manifest['code_sha256']['r8_f3.py']):
        raise ValueError('Historical F3 source/official ID binding differs')
    return source_sha


def historical_v09_code(result_dir, record):
    """Check historical sealed bytes without rewriting provenance to current code."""
    result_dir = Path(result_dir)
    package = result_dir / 'project_version.zip'
    if (digest(package) != V09_PROJECT_SHA256
            or digest(result_dir / 'submission_manifest.json') != record['historical']['v09_manifest_sha256']):
        raise ValueError('Historical V09 package/manifest differs')
    manifest = json.loads((result_dir / 'submission_manifest.json').read_bytes())
    with ZipFile(package) as archive:
        prefix = archive.namelist()[0].split('/')[0]
        index = json.loads(archive.read(prefix + '/SHA256.json'))
        if set(archive.namelist()) != {prefix + '/' + n for n in (*index, 'SHA256.json')}:
            raise ValueError('Historical V09 package members differ')
        for name, item in index.items():
            raw = archive.read(prefix + '/' + name)
            if len(raw) != item['bytes'] or sha256(raw).hexdigest() != item['sha256']:
                raise ValueError('Historical V09 packaged file differs: ' + name)
        for name in ('submission_manifest.json', 'test_ids.json', 'independent_audit.json'):
            if archive.read(prefix + '/' + name) != (result_dir / name).read_bytes():
                raise ValueError('Historical V09 packaged/external record differs: ' + name)
        for name, expected in manifest['code_sha256'].items():
            if sha256(archive.read(prefix + '/' + name)).hexdigest() != expected:
                raise ValueError('Historical V09 source identity differs: ' + name)
    return manifest['code_sha256']
