"""Save the bounded R30 primary-source reading list, including failed retrievals."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'runs/research/mmd-r30-astra/literature'


def fetch(item):
    name, url = item
    rec = {'name': name, 'url': url, 'retrieved_utc': datetime.now(timezone.utc).isoformat()}
    try:
        with urlopen(Request(url, headers={'User-Agent': 'MMD-R30-research/1.0'}), timeout=60) as response:
            data = response.read(5_000_001)
            if len(data) > 5_000_000:
                raise ValueError('Unexpectedly large source')
            rec.update(status=response.status, final_url=response.url, bytes=len(data), sha256=sha256(data).hexdigest())
        (OUT / name).write_bytes(data)
    except Exception as exc:
        rec.update(error=repr(exc))
    return rec


OUT.mkdir(parents=True, exist_ok=False)
sources=json.loads((ROOT/'research/r30/sources.json').read_text())['sources']
with ThreadPoolExecutor(max_workers=2) as executor:
    results=list(executor.map(fetch,sources.items()))
(OUT/'manifest.json').write_text(json.dumps(results,indent=2)+'\n')
print(json.dumps(results,indent=2))
