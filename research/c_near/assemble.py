"""Build only the averaged Encoder subset; not a resume checkpoint."""
import torch
from common import ROOT, OLD, JOB, F0, ASHA, BSHA, PARENTS, ASSETS, checked, identity, sha, read, write

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
settings, endpoint = [read(OLD / f'C/{n}.json') for n in ('settings', 'train')]
for n in ('C/settings.json', 'C/train.json', 'B-images.json', 'inputs.json'):
    checked(OLD/n, ASSETS[n])
assert settings['arm'] == endpoint['arm'] == 'C' and settings['seed'] == 46
assert settings['from_checkpoint'] == F0 and settings['epochs'] == [48,49]
assert settings['bn'] == 'fixed' and settings['ema'] == .99
assert settings['guarded_source'][str(ROOT/'runs/research/c3r-20261214a/A.json')] == ASHA
assert read(OLD/'inputs.json')['canonical_B_sha256'] == BSHA
assert endpoint['updates'] == endpoint['ema_updates'] == 700
assert endpoint['frozen_versions_unchanged'] and endpoint['bn_unchanged'] and endpoint['final_fp32_and_finite']
assert endpoint['final_checkpoint_sha'] == PARENTS['C700'][1]

def load(arm, epoch, updates):
    name, digest = PARENTS[arm]
    path = OLD/'C'/name
    stat = checked(path, digest)
    ch = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
    assert ch['last_epoch'] == epoch and ch['updates'] == updates
    assert ch['ema']['updates'] == updates and ch['ema']['decay'] == .99
    assert identity(path) == stat
    return ch, stat

a, id_a = load('C350', 48, 350)
b, id_b = load('C700', 49, 700)
assert a['order'] == b['order'][:1] and b['order'] == endpoint['order']
assert len({tuple(sorted(v)) for v in b['order']}) == 1 and all(len(set(v)) == 700 for v in b['order'])
left, right = a['ema']['module'], b['ema']['module']
wanted = {'encoder.'+k: tuple(shape) for k,shape in settings['trainable'].items()}
assert len(left) == len(right) == 775 and left.keys() == right.keys() and len(wanted) == 222
assert set(wanted) <= left.keys()
assert sum(left[k].numel() for k in wanted) == settings['trainable_count'] == 12592896
assert len(a['optimizer']['state']) == len(b['optimizer']['state']) == 222
assert {float(v['step']) for v in a['optimizer']['state'].values()} == {350}
assert {float(v['step']) for v in b['optimizer']['state'].values()} == {700}
mid = {}
changed = 0
for k, x in left.items():
    y = right[k]
    assert x.dtype == y.dtype and x.shape == y.shape, k
    if k not in wanted:
        assert torch.equal(x,y), k
        continue
    assert x.dtype == torch.float32 and tuple(x.shape) == wanted[k]
    assert torch.isfinite(x).all() and torch.isfinite(y).all(), k
    changed += not torch.equal(x, y)
    mid[k] = torch.lerp(x, y, .5)
    assert torch.isfinite(mid[k]).all(), k
assert changed > 0
out = JOB/'midpoint-encoder.pt'
torch.save(mid, out)
write(JOB/'identities.json',dict(parent_sha={a:digest for a,(_,digest) in PARENTS.items()}, parent_stat={'C350':id_a,'C700':id_b},
      frozen_exact=553, averaged_encoder=222, changed_encoder=changed, model_dtypes='696 FP32, 78 int64, 1 bool',
      A700_sha=ASHA, B700_sha=BSHA, seed=46, ema_decay=.99, endpoint_updates=[350,700], midpoint_sha=sha(out)))
