"""Metadata-only inventory, against GitHub API v1 release asset sizes/digests."""
import json
import sys
from pathlib import Path

# GET api.github.com/repos/capsule2077/H2-DETR/releases/tags/v1, the release
# linked by the official model zoo. Never open weight files in this inventory.
OFFICIAL = {
    'h2detr_visdrone_s.pth':(40763671,'1c556817f9a4ae1662a2331dd4c8c8de7a403f4de4c666f90fbb9c3762c22258'),
    'h2detr_visdrone_m.pth':(80080343,'a2a07513eed245bfccec1f78270666a8bc8e37a8c3ac2ccabde88490e1ba433b'),
    'h2detr_m.pth':(80469380,'6b04dd28c0e91bcff1a8295ce9ba01bc65900daa2a4a7205ee1a0a8567f017e5'),
    'h2detr_l.pth':(134169052,'2eca23f0265606f85db788c4afb72b4e834da530b049373ba16373a355c6f4aa'),
    'h2detr_x.pth':(215074240,'131805924e34e666f7262be01dd7b433e58540f00996fe2e7a3d222d7b7f9777')
}

def inventory(root):
    for file,(size,sha) in OFFICIAL.items():
        try: got=(root/file).stat().st_size
        except FileNotFoundError: got=None
        yield dict(name=file,expected_bytes=size,present_bytes=got,official_sha256=sha,
                   status='SIZE_MATCH_PENDING_DIGEST' if got==size else 'MISSING' if got is None else 'SIZE_MISMATCH')

if __name__=='__main__': print(json.dumps(list(inventory(Path(sys.argv[1]))),indent=2))
