"""Read-only Windows byte inventory; no detector, image decoding, metrics or test statistics."""
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile

from r32_production import ROOT, R29, STATIC, R31_HEAD, V12_PROJECT, V12_RESULT, checked, read, require, sha

R32 = ROOT / 'runs/ops/r32-production/v14-v15-01'
HEAD = ROOT / 'runs/research/mmd-r31-astra/models/RealCredit-full.joblib'
X_REPORT = 'dd0ee23f7b4e3822bc9ef3af13a74dd4606039abfc39edcfb4a73990c2322799'


def inventory():
    items = {}

    def record(path, expected):
        path = checked(path, expected)
        items[path.relative_to(ROOT).as_posix()] = dict(bytes=path.stat().st_size, sha256=expected)
        return path

    for n, h in STATIC.items():
        record(ROOT/n, h)
    old_freeze = read(record(R32/'input.json', '6dca8521dc338bfb2a53326dbe2f2e26ba899ff72f6f9b8a74a38e735f792d94'))
    for n, h in old_freeze['code'].items():
        record(ROOT/n, h)
    record(HEAD, R31_HEAD)
    for k in ('R6', 'R7'):
        n, h, _ = read(ROOT/'r31_astra_config.json')['sources'][k]
        record(ROOT/'runs/research/mmd-r31-astra/input'/(n+'.json.gz'), h)
    a = read(ROOT/'mmd_r29_production_assets.json')
    ids = read(record(ROOT/a['test_identity'], a['test_identity_sha256']))['official_visible_ids']
    stems = {Path(s).stem for s in ids}
    require(len(ids) == len(stems) == 1000, 'Wrong official names')
    for m in a['members']:
        n = m['path'] if 'path' in m else a['source_roots'][m['root']]+'/'+m['id']+'.json.gz'
        record(ROOT/n, m['sha256'])
    with ZipFile(record(R29/'V12/project_version.zip', V12_PROJECT)) as z:
        v12 = json.loads(z.read('V12/submission_manifest.json'))
    record(R29/'V12/results.zip', V12_RESULT)
    record(R29/'identity.json', v12['shared_identity_sha256'])
    index = read(record(R29/'shared/index.json', v12['shared_index_sha256']))
    record(R29/'shared/plan.json', index['plan_sha256'])
    require(set(index['shards']) == {f'{s}/{k}' for s in stems for k in range(4)}, 'Wrong view set')
    for key, h in index['shards'].items():
        checked(R29/'shared/views'/(key+'.json.gz'), h)
    x = R32/'cache/XFinal'
    rr = read(record(x/'report.json', X_REPORT))
    require(rr['images']==1000 and rr['source']=='XFinal' and not rr['classwise_nms'] and
            rr['test_identity_sha256']==a['test_identity_sha256'] and
            rr['checkpoint_sha256']=='592ccd9ca0c2e9bb4d7418f5854584cef18e0416050490514aad0b9271c136ff','Wrong XFinal report')
    record(x/'candidates.json.gz', rr['candidate_sha256'])
    for version, results, project in (
        ('V14','a42faf6a3c2240269628847dd8b00ca1bcba73aa6f265ee6203bbecc30c53c94','f867ffc5ab6b4a9c3037c7600b47981a96bc72432a388a07e706f8150b278f50'),
        ('V15','0fa55482ad2276d77a5e69b2acd8dc6cad08582e67592eb9308080e0fdf2bc5c','23073bd68795d94b431ce2283729d70239c2c1974f66f1ab249023e07e62c455')):
        record(R32/'delivery'/version/'results.zip', results)
        record(R32/'delivery'/version/'project_version.zip', project)
    record(ROOT/'runs/ops/r15-research/deimv2/DEIMv2-f005f50ce565e63f6c298feccb51901a98c3d035.zip',
           'cb9ad7c72b25ab22388c30631ded5a2ffaf54e897bdd421777d3a482923e5a9e')
    return dict(passed=True, machine=platform.node(), utc=datetime.now(timezone.utc).isoformat(),
                official_names=len(stems), historical_streams=len(a['members']), individual_view_hashes_verified=len(index['shards']),
                test_images_opened=0, detector_forwards=0, files=items)


if __name__ == '__main__':
    print(json.dumps(inventory(), indent=2))
