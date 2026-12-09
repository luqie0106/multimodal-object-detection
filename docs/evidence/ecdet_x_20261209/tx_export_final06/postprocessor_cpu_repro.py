import sys, json
sys.path.insert(0, sys.argv[1])
import torch
from engine.core import YAMLConfig  # noqa: registers modules
from engine.edgecrafter.postprocessor import PostProcessor

torch.manual_seed(0)
pp = PostProcessor(num_classes=12, use_focal_loss=True, num_top_queries=300).eval()
logits = torch.randn(1, 300, 12) * 3
boxes = torch.rand(1, 300, 4) * 0.5 + 0.1
W, H = 640, 360
orig = torch.tensor([[W, H]], dtype=torch.float32)   # dataset convention [w, h]
res = pp({"pred_logits": logits, "pred_boxes": boxes.clone()}, orig)[0]

def ref(size, boxes=boxes, logits=logits):
    s, idx = torch.topk(logits.sigmoid().flatten(1), 300, dim=1)
    q = idx.div(12, rounding_mode="floor")
    cx, cy, bw, bh = boxes[0, q[0]].unbind(-1)
    xyxy = torch.stack((cx - bw/2, cy - bh/2, cx + bw/2, cy + bh/2), -1)
    return idx.remainder(12)[0], s[0], xyxy * size

old_scale = torch.stack((orig[0][1], orig[0][0], orig[0][1], orig[0][0]))   # buggy (h,w,h,w)
new_scale = torch.stack((orig[0][0], orig[0][1], orig[0][0], orig[0][1]))   # (w,h,w,h)
out = {}
for name, sc in (("old_hwhw", old_scale), ("fixed_whwh", new_scale)):
    l, s, b = ref(sc)
    out[name] = {
        "labels_exact": bool(torch.equal(res["labels"], l)),
        "scores_close": bool(torch.allclose(res["scores"], s, rtol=1e-5, atol=1e-6)),
        "xyxy_close": bool(torch.allclose(res["boxes"], b, rtol=1e-5, atol=1e-4)),
        "max_abs_xyxy_delta": float((res["boxes"] - b).abs().max()),
    }
print(json.dumps(out, indent=1))
