"""Frozen label-free COCO region encoder. TX, CPU only. No E5 or pool input."""
import os, sys, time, json, resource
from pathlib import Path
import torch
from torch.nn.functional import layer_norm

D = Path(__file__).resolve().parents[1]
ROOT = Path.home() / 'projects/mmd'
OLD = ROOT/'runs/research/astra-profile-20261221a/source'
sys.path.insert(0, str(OLD))
import detector as d
from pilot import holdout
from torchvision.ops import box_convert

W = ROOT/'runs/research/astra-profile-cpu-20261221a/73cbd019.pth'
torch.set_num_threads(1)
d.cv2.setNumThreads(1)


def axes():
    # detector.trainset verifies the annotation/split identity and class order.
    # Only filenames and dimensions enter the encoder.
    train = d.trainset()
    h = holdout()
    assert not {r['file_name'] for r in h} & {r['file_name'] for r in train}
    return [{k: r[k] for k in ('file_name', 'width', 'height')} for r in train+h]


@torch.no_grad()
def extract(m, row):
    x = d.image(row)
    im, _ = m.base.transform([x])
    assert im.image_sizes == [(576, 1024)]
    fmap = m.base.backbone(im.tensors)
    boxes, _ = m.base.rpn(im, fmap)
    roi = m.base.roi_heads
    z = roi.box_roi_pool(fmap, boxes, im.image_sizes)
    feat = torch.cat([roi.box_head(a) for a in z.split(64)])
    s, b = roi.box_predictor(feat)
    p = s[:, m.ids].softmax(-1)
    experts = b.reshape(-1, 91, 4)[:, m.ids]
    mean = (p[:, :, None]*experts).sum(1)
    assert torch.isfinite(feat).all() and torch.isfinite(experts).all() and torch.isfinite(p).all()
    return dict(key=Path(row['file_name']).stem, proposal=boxes[0], x=layer_norm(feat, (1024,)),
                experts=experts, p=p, delta=mean)


if __name__ == '__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and Path.cwd()==ROOT
    assert d.sha(OLD/'detector.py')=='c61a56839f4179cec6e79b4f2bd5c7bc2e74990ac1931c01bbb7a96bd0dd2858'
    rows = axes()
    start = time.monotonic()
    m = d.Profiles(W).eval()
    print(dict(donor=d.DONOR, tensors=m.donor_tensors, torch=torch.__version__, pid=os.getpid()))
    done = 0
    for i in range(*map(int,sys.argv[1:])):
        f = D/'cache'/f'{i:04}.pt'
        if f.exists():
            continue
        data = extract(m, rows[i])
        tmp = f.with_suffix('.partial')
        torch.save(data, tmp)
        tmp.rename(f)
        done += 1
        if done <= 2 or done%25==0:
            print(json.dumps(dict(sec=time.monotonic()-start, images=done, last=i,
                                  proposals=len(data['x']), rss_kib=resource.getrusage(0).ru_maxrss)))
    print('COMPLETE', done, time.monotonic()-start, torch.cuda.is_initialized())
