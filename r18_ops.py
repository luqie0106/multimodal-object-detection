"""Process-local MMCV-lite bridge: only NMS and torchvision RoIAlign supported.

Official MMCV Python operators/configuration are retained. Unsupported compiled
ops raise at execution, rather than pretending to be implemented. No installed
package is edited. Import before importing mmdet.models.
"""
from types import SimpleNamespace


def install():
    import torch
    import torchvision
    from mmcv.utils import ext_loader
    if getattr(ext_loader, '_r18_bridge', False):
        return
    if torch.__version__ != '2.7.1+cu128' or torchvision.__version__ != '0.22.1+cu128':
        raise RuntimeError('R18 requires pinned official torch2.7.1/vision0.22.1 cu128 wheels')

    def nms(boxes, scores, iou_threshold, offset=0):
        if offset != 0:
            raise ValueError('Only continuous xyxy offset=0 is admitted')
        # CUDA NMS expects float32; score ordering and output indices retained.
        return torchvision.ops.nms(boxes.float(), scores.float(), iou_threshold)

    def unavailable(name):
        def fail(*args, **kwargs):
            raise NotImplementedError('R18 unsupported MMCV compiled op: ' + name)
        return fail

    def load_ext(name, funcs):
        if name != '_ext':
            raise NotImplementedError('Unexpected MMCV extension: ' + name)
        return SimpleNamespace(**{f: nms if f == 'nms' else unavailable(f) for f in funcs})

    ext_loader.load_ext = load_ext
    ext_loader._r18_bridge = True
    import mmcv.ops
    original_batched_nms = mmcv.ops.batched_nms
    def fp32_batched_nms(boxes, scores, idxs, nms_cfg, class_agnostic=False):
        # Cast BEFORE class offsets: high-resolution fp16 offsets can overflow.
        with torch.autocast(device_type=boxes.device.type, enabled=False):
            return original_batched_nms(boxes.float(),scores.float(),idxs,nms_cfg,class_agnostic)
    mmcv.ops.batched_nms = fp32_batched_nms


def register_roi_extractor():
    import torch
    from mmdet.registry import MODELS
    from mmdet.models.roi_heads.roi_extractors import SingleRoIExtractor
    @MODELS.register_module()
    class R18FP32RoIExtractor(SingleRoIExtractor):
        def forward(self, feats, rois, roi_scale_factor=None):
            # Large RoI area and coordinates require float32 even under AMP.
            with torch.autocast(device_type=feats[0].device.type, enabled=False):
                result=super().forward(tuple(f.float() for f in feats),rois.float(),roi_scale_factor)
            return result.to(feats[0].dtype)


def check(device='cpu'):
    import torch
    import torchvision
    install()
    from mmcv.ops import RoIAlign, batched_nms
    x = torch.arange(64., device=device).reshape(1, 1, 8, 8).requires_grad_()
    rois = torch.tensor([[0., 1., 1., 6., 6.]], device=device)
    op = RoIAlign(3, sampling_ratio=0, aligned=True, use_torchvision=True)
    y = op(x, rois)
    reference = torchvision.ops.roi_align(x, rois, 3, 1., 0, True)
    torch.testing.assert_close(y, reference)
    y.sum().backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
    boxes = torch.tensor([[0.,0.,10.,10.],[1.,1.,9.,9.],[0.,0.,10.,10.]], device=device)
    scores = torch.tensor([.9,.8,.7], device=device)
    dets, keep = batched_nms(boxes, scores, torch.tensor([0,0,1],device=device), dict(type='nms',iou_threshold=.5))
    assert keep.tolist() == [0,2]
    return {'device': device, 'roi_align_forward_backward': True, 'class_nms': True,
            'roi_align_aligned': True, 'torch': torch.__version__, 'torchvision': torchvision.__version__,
            'unsupported_ops': 'raise NotImplementedError'}
