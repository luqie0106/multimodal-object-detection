"""CPU-only preparation must not generate a runnable GPU authorization."""
import json,re
from pathlib import Path
import fit
PREP_AUTHORIZATIONS=(
    'Sentinel_2f2b15f967708191a5e9e06a873b40e1',
    'Sentinel_2cc08dd3c1cc8191a929a53bd71b9a9f',
    'Sentinel_a40107491d1c81918b1f08a713f07274',
)
RUN=fit.ROOT/'runs/research/astra-codino-frozen-transfer-20261218a'
def gpu_authorization():
    # Deliberately absent in frozen CPU preparation. A later separately
    # approved admission binds the actual owner message to these exact bytes.
    p=fit.HERE/'gpu-approval.local.json'
    if not p.is_file():raise RuntimeError('Frozen preparation is HOLD; no separately approved GPU admission')
    a=json.loads(p.read_text())
    k=a['owner_authorization']
    assert re.fullmatch(r'Sentinel_[a-f0-9]{32}',k) and k not in (*PREP_AUTHORIZATIONS,fit.REF,fit.RECOVERY)
    assert a['scope']=='one_bounded_frozen_swinl_gpu_admission_no_full_training'
    assert a['manifest_sha256']==fit.sha(fit.HERE/'SHA256SUMS')
    return k
