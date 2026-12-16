"""Pinned immutable C branch assets; any new output is confined to JOB."""
from pathlib import Path
import hashlib
import importlib.util
import json

ROOT = Path.cwd().resolve()
SRC = Path(__file__).resolve().parent
FIRST = ROOT / 'runs/research/c-near-20261216a'
FIRST_RECEIPT = '5824aacaa0e45eca8133680c2f363ace5c104d06644b6e950f240ff7a1932ee5'
JOB = ROOT / 'runs/research/c-near-20261216a-import-resume'
OLD = ROOT / 'runs/research/native-g-paired-20261216a'
F0 = '4d6a247891b5fdbb8d9916d27ef0c31b3bbe1e0b75b3602d25ef62cd5f495748'
ASHA = '69f8802e854f4fb58b7cc062e6b04bbb57aa93d2f27dcb5d9896e55c9f661665'
BSHA = '3a5e334c61ebf374c2dd00e3213503171b71564f71c5ac66ea538074ce12a34a'
PARENTS = {
    'C350': ('epoch48.pth', 'ba61a7d9c0e55c3d1e82ab4a68cb2d9df958b57a1075369d5b49a4d61812c438'),
    'C700': ('final.pth', '5e830a678e96aac68f3bb28a74cf5f1d5fe9dbabcc61c85a94759bb12a20bfc8'),
}
ASSETS = {
    'C/settings.json': 'c701336c3a9dce11cea96864e05948905c7a03d29903ed1a68feb06e8c196448',
    'C/score-internal.pkl': 'afea66fffac1cfd895739bc95b56f0cd5715d889ea595991925dcdede8c6f73d',
    'C/train.json': '322e68dc8462f18a337952469a8bc2fa0444c18666227321995e12ad2cd01a3c',
    'C/native.json.gz': '68ce95882e4803589a7921f3e04b26cc9ef0a2fa82ee75afb67002bc60f96ea3',
    'C/queries.npz': 'e1b02ace0d0bcfd1d79a18e2a6c8da62f513b03e5e265da653c5190414da857e',
    'source/export.py': '5d0bcb4e1147ff94f6d901d653941cf3658f2a4adffbbec28fb322ff9550dc64',
    'source/score.py': '045fc3bf9cc175578accd706969a79e0fba81541a3912d657b114c08cb0ecc74',
    'B-images.json': '45cbd2f2ce9df47fb70ff6c2585c2a02413b974143d9513eaa8062d59d8b4492',
    'inputs.json': '681821879367581e098190def3a346ad36cc15ae329d21b5d1601a74498438c2',
}
BUDGET = dict(gpu_s=180, cpu_core_s=480, wall_s=480, ram=6<<30, reserved=2<<30, disk=int(.8*(1<<30)))


def sha(path):
    with path.open('rb') as fp:
        d = hashlib.sha256()
        for block in iter(lambda: fp.read(1<<20), b''):
            d.update(block)
        return d.hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, val):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(val, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
    tmp.replace(path)


def identity(path):
    s = path.stat()
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)


def checked(path, digest):
    st = identity(path)
    assert len(digest) == 64 and sha(path) == digest and st == identity(path), path
    return st


def import_old(name):
    path = OLD / 'source' / (name + '.py')
    checked(path, ASSETS['source/' + path.name])
    spec = importlib.util.spec_from_file_location('parent_' + name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
