import json
import fit
PREP_AUTHORIZATIONS=('Sentinel_a33c66638d1881919ee9a74152545c11',)
OWNER='Sentinel_f6f84dffc7088191a5074f0ba501a7d0'
CARD='Sentinel_c22dfca2c6d881919591b424d4c4b43e'
CLARIFICATION='Sentinel_04ccd78d25908191bae35b46aee85f85'
RUN=fit.ROOT/'runs/research/astra-codino-msda-route-a-20261218a'
def gpu_authorization():
    p=fit.HERE/'gpu-route-a-approval.local.json'
    if not p.is_file():raise RuntimeError('A Route HOLD')
    a=json.loads(p.read_text())
    assert (a['owner_authorization'],a['approval_card'],a['owner_clarification'])==(OWNER,CARD,CLARIFICATION)
    assert a['scope']=='true_cuda_parity_then_two_warmup_and_up_to_four_measured_updates_only'
    assert a['manifest_sha256']==fit.sha(fit.HERE/'ROUTE-A-RUN-SHA256SUMS')
    return OWNER
