"""Verify the exact archived V12 H600 source files; standard library only."""
import argparse
import hashlib
import json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--root', type=Path, default=Path.home()/'Documents/mmd/runs/research/mmd-r29-astra')
a = p.parse_args()
manifest = json.loads(Path(__file__).with_name('v12_missing_assets.json').read_text())
for row in manifest['files']:
    file = a.root/row['relative']
    assert file.stat().st_size == row['bytes'], str(file)
    assert hashlib.sha256(file.read_bytes()).hexdigest() == row['sha256'], str(file)
print(f"Verified {len(manifest['files'])} files, {manifest['total_bytes']} bytes; no inference performed.")
