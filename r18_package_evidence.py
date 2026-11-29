"""Package closed R18 preparation evidence only, excluding weights and envs."""
import hashlib
import json
from pathlib import Path
import zipfile

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'runs/ops/r18-preparation'


if __name__=='__main__':
    files=[]
    for p in OUT.rglob('*'):
        if p.is_file() and p.suffix in ('.json','.txt','.log','.jsonl','.yml','.gz','.xml','.py','.ps1') and p.name not in ('manifest.json',):
            files.append(p)
    manifest={p.relative_to(OUT).as_posix():{'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in files}
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    with zipfile.ZipFile(OUT/'evidence.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in files+[OUT/'manifest.json']:z.write(p,p.relative_to(OUT).as_posix())
    print('R18 evidence packaged:',OUT/'evidence.zip')
