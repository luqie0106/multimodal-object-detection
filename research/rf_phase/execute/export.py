"""One B700-native RF EMA forward per fixed crop translation (0, 8, 16)."""
import hashlib
import time
from importlib.metadata import version
from pathlib import Path
import os
import sys
import numpy as np
import torch

SRC = Path(__file__).resolve().parent
JOB = SRC.parent
ROOT = Path.cwd().resolve()
R20 = ROOT/'runs/research/r20-lgf-20261215a'
OLD = ROOT/'runs/research/rf2-a-to-f-20261216a/src'
sys.path[:0] = [str(OLD), str(ROOT), str(ROOT/'runs/research/rf_medium_lowenc_20261211'),
               str(ROOT/'.r45-envs/rfdetr-lowenc/lib/python3.10/site-packages')]
from assets import B, RF_LIB, sha, read, write
from rfdetr.config import RFDETRMediumConfig, TrainConfig
from rfdetr.training import RFDETRDataModule, RFDETRModelModule
from rfdetr.utilities.tensors import NestedTensor

BSHA = '3a5e334c61ebf374c2dd00e3213503171b71564f71c5ac66ea538074ce12a34a'
CKSHA = 'debae63b7ca21c4446818547ad22c0ec1416c63d9d2eefeb9bb5d59d4bdc43e0'
RUNTIME = '3b0629bc04e263f292e1881042cb693cf77c5bec5093385a13db618f513d76a7'
OFFSETS = (0, 8, 16)
PEAK = int(3.5 * (1 << 30))


def dimensions(s):
    data = s.tensors
    assert data.ndim == 4 and data.shape[:2] == (1, 3)
    hp, wp = data.shape[-2:]
    assert hp % 32 == wp % 32 == 0
    if s.mask is None:
        assert s.no_padding
        return hp, wp
    good = ~s.mask[0]
    h = int(good[:, 0].sum())
    w = int(good[0, :].sum())
    assert h > 0 and w > 0 and bool(good[:h, :w].all()) and int(good.sum()) == h*w
    return h, w


def reframe(s, axis, t, h, w, certify=False):
    x = s.tensors.clone()
    if axis == 0:
        x[..., :h, :w] = 0
        x[..., :h, t:t+w-16] = s.tensors[..., :h, :w-16]
        if certify:
            assert torch.equal(x[..., :h, t:t+w-16], s.tensors[..., :h, :w-16])
            assert torch.count_nonzero(x[..., :h, :t]) == torch.count_nonzero(x[..., :h, t+w-16:w]) == 0
    else:
        x[..., :h, :w] = 0
        x[..., t:t+h-16, :w] = s.tensors[..., :h-16, :w]
        if certify:
            assert torch.equal(x[..., t:t+h-16, :w], s.tensors[..., :h-16, :w])
            assert torch.count_nonzero(x[..., :t, :w]) == torch.count_nonzero(x[..., t+h-16:h, :w]) == 0
    n = NestedTensor(x, s.mask, s.no_padding)
    if certify:
        assert (n.mask is s.mask and n.no_padding == s.no_padding and dimensions(n) == (h,w))
        assert torch.equal(x[..., h:, :], s.tensors[..., h:, :])
        assert torch.equal(x[..., :h, w:], s.tensors[..., :h, w:])
    return n


def roundtrip(q, t, axis, h, w, H, W):
    off = np.array([t,0,t,0] if axis == 0 else [0,t,0,t],dtype=np.float32)
    fac = np.array([W/w,H/h,W/w,H/h], dtype=np.float64)
    return float(np.abs((((q-off).astype(np.float64)*fac)/fac)+off-q).max(initial=0))


def persist(rows, meta, n, stem, shapes, peak, elapsed):
    tmp = JOB/'native.partial.npz'
    with tmp.open('wb') as fp:
        np.savez(fp, raw=rows[:n], stem=np.array(stem), affine=np.array(meta,dtype=np.int32),
                 shapes=np.array(shapes,dtype=np.int32), views=np.array(OFFSETS))
    tmp.replace(JOB/'native.npz')
    print('PRESERVED', n, peak, elapsed, flush=True)


if __name__ == '__main__':
    start = time.monotonic()
    remain = float(os.environ['PHASE_GPU_DEADLINE'])
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    assert version('rfdetr') == '1.12.1'
    assert sha(RF_LIB/'runtime.py') == RUNTIME
    assert sha(B) == BSHA
    val = R20/'rfdata/B/valid/_annotations.coco.json'
    cfg = read(OLD/'original_a.json')
    ck_path = R20/'R/last.ckpt'
    assert sha(val) == BSHA
    # Checkpoint content identity, not the seed1 training directory.
    proof=read(JOB/'inputs.json')
    st=ck_path.stat()
    assert proof['verified'] and proof['checkpoint_sha256']==CKSHA
    assert [st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns]==proof['stat']
    raw = read(B)
    ims = {int(i['id']):i for i in raw['images']}
    assert len(ims) == 700 and len({Path(x['file_name']).stem for x in ims.values()}) == 700
    assert torch.cuda.device_count() == 1 and '5050' in torch.cuda.get_device_name()
    mc = RFDETRMediumConfig(**cfg['model'])
    assert mc.patch_size == 16 and mc.num_windows == 2 and mc.resolution == 1024 and mc.num_select == 300
    mc.pretrain_weights = None
    td = {**cfg['train'], 'dataset_dir':str(val.parent.parent), 'eval_batch_size':1}
    tc = TrainConfig(**td)
    assert tc.num_workers == 2 and not tc.square_resize_div_64
    module = RFDETRModelModule(mc, tc, load_encoder_weights=False)
    ck = torch.load(ck_path, map_location='cpu', weights_only=False)
    assert ck['epoch'] == 49
    ema = next(v['average_model_state_dict'] for v in ck['callbacks'].values() if 'average_model_state_dict' in v)
    module.model.load_state_dict({k.removeprefix('module.model.'):v for k,v in ema.items()
                                  if k.startswith('module.model.')}, strict=True)
    del ck, ema
    module.model.cuda().eval()
    data = RFDETRDataModule(mc, tc)
    data.setup('validate')
    rows = np.zeros((700,3,300,6), dtype=np.float32)
    meta, names, shapes, done = [], [], [], set()
    max_roundtrip, reserve = 0., 0
    try:
        with torch.inference_mode():
            for n,(samples, targets) in enumerate(data.val_dataloader(),start=1):
                ident = int(targets[0]['image_id'])
                im = ims[ident]
                stem = Path(im['file_name']).stem
                assert ident not in done
                H, W = tuple(int(v) for v in targets[0]['orig_size'])
                h, w = dimensions(samples)
                assert (H,W) == (im['height'], im['width']) and min(h,w)>80 and max(h,w)<=1333
                axis = hashlib.sha256(stem.encode()).digest()[0]&1
                sizes = torch.tensor([[h,w]], device='cuda')
                for k,t in enumerate(OFFSETS):
                    view = reframe(samples, axis, t, h, w, certify=n<=32)
                    with torch.autocast('cuda', dtype=torch.float16):
                        pred = module.postprocess(module.model(view.to('cuda')),sizes)[0]
                    q = pred['boxes'].float().cpu().numpy()
                    score = pred['scores'].float().cpu().numpy()
                    cls = pred['labels'].cpu().numpy()
                    assert q.shape == (300,4) and score.shape == cls.shape == (300,)
                    assert np.isfinite(q).all() and np.isfinite(score).all()
                    assert np.all(q[:,2:]>=q[:,:2]) and np.all((0<=score)&(score<=1))
                    assert np.all((0<=cls)&(cls<=12))
                    rows[n-1,k,:,:4] = q
                    rows[n-1,k,:,4] = score
                    rows[n-1,k,:,5] = cls
                    if n<=32:
                        max_roundtrip = max(max_roundtrip, roundtrip(q,t,axis,h,w,H,W))
                    reserve = torch.cuda.max_memory_reserved()
                    if reserve>PEAK or time.monotonic()>=remain-2:
                        raise RuntimeError('GPU reserved or lock budget')
                names.append(stem)
                done.add(ident)
                meta.append((H,W,h,w,axis))
                shapes.append(tuple(samples.tensors.shape[-2:]))
                if n == 8:
                    t8 = time.monotonic()
                if n == 32:
                    now = time.monotonic()
                    # Include startup, deadline is already the cumulative locked interval.
                    estimate = now + (now-t8)/24*(700-n)*1.04 + 8
                    passed = max_roundtrip<1e-4 and estimate<remain
                    write(JOB/'admission.json',dict(images=n, measured_seconds=now-start, steady_seconds_per_image=(now-t8)/24,
                          expected_finish_from_process_start_s=estimate-start, reserved_bytes=reserve,
                          roundtrip_max_input_px=max_roundtrip, same_mask_and_crop=True, paired_batch_shape=1,
                          passed=passed, checkpoint_sha256=CKSHA, label_sha256=BSHA))
                    print('ADMISSION',n,estimate-start,reserve,max_roundtrip,passed,flush=True)
                    if not passed:
                        raise RuntimeError('first32 resource/affine gate')
                if n%100==0:
                    print('FORWARD',n,'seconds',round(time.monotonic()-start,3),'reserved',reserve,flush=True)
        assert done == set(ims)
    finally:
        if names:
            persist(rows, meta, len(names), names, shapes, reserve, time.monotonic()-start)
    assert len(done)==700
    write(JOB/'native.json',dict(views=OFFSETS, rows_per_view=len(done)*300, images=len(done), checkpoint_sha256=CKSHA,
                               sha256=sha(JOB/'native.npz'), peak_reserved_bytes=reserve,
                               seconds=time.monotonic()-start, model=mc.model_dump(mode='json')))
