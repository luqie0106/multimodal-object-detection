"""Offline setup: no installer, env mutation or remote model code. Verify all wheel bytes; native tokenizers extension uses ephemeral exec-capable filesystem."""
from pathlib import Path
import hashlib,json,os,sys,tempfile,zipfile
from blind import D,hashf
p=json.loads((D/'pins.json').read_text()); f=D/'vendor';f.mkdir(exist_ok=True)
b=Path(tempfile.gettempdir())/'dot-florence-tokenizers-v0191-20261222';b.mkdir(mode=0o700,exist_ok=True);assert b.stat().st_uid==os.getuid() and not b.is_symlink()
for n,h in p['wheels'].items():
 w=D/'wheels'/n;assert hashf(w)==h; dest=b if n.startswith('tokenizers-') else f
 with zipfile.ZipFile(w) as z:
  for m in z.infolist():
   if m.is_dir():continue
   k=(dest/m.filename).resolve();assert k.is_relative_to(dest) and not k.is_symlink()
   data=z.read(m); k.parent.mkdir(parents=True,exist_ok=True)
   if not k.exists():k.write_bytes(data)
   assert k.read_bytes()==data
print(str(b))
