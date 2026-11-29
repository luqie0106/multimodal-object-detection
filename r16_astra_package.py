"""Small R16 Astra evidence packaging and byte-level local acceptance."""
import os
if os.name == 'nt':
    import ctypes
    from ctypes import wintypes
    ctypes.windll.kernel32.SetPriorityClass.argtypes = [wintypes.HANDLE,wintypes.DWORD]
    assert ctypes.windll.kernel32.SetPriorityClass(wintypes.HANDLE(-1),0x4000)
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path('runs/val/mmd-r16-astra')
SOURCE = ['r16_astra_research.py','r16_astra_package.py','mmd_r16_astra_frozen.json',
          'run_mmd_r16_astra_windows.ps1','tests/test_r16_astra.py']


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def write(p, obj):
    p.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')


def package():
    out = ROOT/'evidence.zip'
    assert not out.exists()
    for f in SOURCE:
        target = ROOT/'source'/f
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(Path(f).read_bytes())
    records = [{'path':p.relative_to(ROOT).as_posix(),'bytes':p.stat().st_size,'sha256':sha(p)}
               for p in sorted(ROOT.rglob('*')) if p.is_file()
               and p.name not in ['artifact_manifest.json','evidence.zip','local_acceptance.json']
               and 'package-first' not in p.parts]
    write(ROOT/'artifact_manifest.json',{'records':records,'files':len(records)})
    with zipfile.ZipFile(out,'x',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for r in records:
            z.write(ROOT/r['path'],r['path'])
        z.write(ROOT/'artifact_manifest.json','artifact_manifest.json')
    print(json.dumps({'archive':str(out),'bytes':out.stat().st_size,'sha256':sha(out)}))


def accept():
    manifest = json.loads((ROOT/'artifact_manifest.json').read_bytes())
    for r in manifest['records']:
        p = ROOT/r['path']
        assert p.stat().st_size == r['bytes'] and sha(p) == r['sha256'],str(p)
    ledger = json.loads((ROOT/'ledger.json').read_bytes())
    for name,e in ledger.items():
        p = ROOT/'predictions'/f'{name}.json.gz'
        assert sha(p) == e['prediction_sha256']
    exits = {p.parent.name:int(p.read_text(encoding='utf-8-sig').strip())
             for p in (ROOT/'logs').glob('*/exit_code.txt')}
    write(ROOT/'local_acceptance.json',{'passed':True,'files_verified':len(manifest['records']),
        'prediction_files_verified':len(ledger),'exit_codes':exits,
        'source_equal':{f:sha(Path(f))==sha(ROOT/'source'/f) for f in SOURCE},
        'limits':'Byte/hash verification, not repeated full H600 scoring on Mac.'})
    print((ROOT/'local_acceptance.json').read_text())


if __name__ == '__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['package','accept'])
    args=ap.parse_args()
    globals()[args.mode]()
