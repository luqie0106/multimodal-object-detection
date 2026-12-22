"""Detached CPU readout: waits for the extraction PID's exit using pidfd (no polling).
If extraction failed, preserve all successful image seals; do not relaunch it here."""
import os,sys,select,subprocess
from pathlib import Path
d=Path(__file__).resolve().parent;p=int(sys.argv[1]);assert d.name=='dot-region-semantics-1222'
try:
 fd=os.pidfd_open(p);s=select.poll();s.register(fd,select.POLLIN);s.poll()
except ProcessLookupError:pass
n=len(list((d/'rows').glob('*.sha256')))
if n!=96:raise SystemExit(f'Extraction incomplete: {n}/96 seals; preserve, do not fit partial as final.')
for m in (48,96):
 subprocess.run([sys.executable,'-Bu',str(d/'assess.py'),str(m)],check=True)
