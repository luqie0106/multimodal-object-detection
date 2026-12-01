"""Create a strictly allowlisted Astra-only result bundle, after all workloads exit."""
import json
from pathlib import Path
import zipfile
from r24_data import read, save, sha

root=Path('runs/research/mmd-r27-astra')
files=[]
for pattern in ('*.json','predictions/*.gz','scores/*.json','models/*.joblib','decisions-*.npz',
                'shuffle/*.npz','logs/*/*.log','logs/*/exit_code.txt'):
    files.extend(p for p in root.glob(pattern) if p.is_file() and p.name!='exports.json')
files=sorted(set(files))
assert all(root in p.parents and 'prepared.npz'!=p.name for p in files)
manifest={p.as_posix():dict(bytes=p.stat().st_size,sha256=sha(p)) for p in files}
save(root/'exports.json',dict(files=manifest,total_bytes=sum(v['bytes'] for v in manifest.values())))
with zipfile.ZipFile(root/'delivery.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
    for p in [*files,root/'exports.json']: z.write(p,p.as_posix())
save(root/'delivery.json',dict(files=len(files)+1,archive_bytes=(root/'delivery.zip').stat().st_size,
                             sha256=sha(root/'delivery.zip'),scope='Explicit Astra predictions/models/stats/logs; no public native assets or prepared feature cache'))
print(json.dumps(read(root/'delivery.json')))
