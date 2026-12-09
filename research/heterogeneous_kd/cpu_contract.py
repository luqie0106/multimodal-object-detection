"""Small tensor contract validation. Run on tx, never a detector efficacy test."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import socket
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not os.sys.platform.startswith("linux") or "TX" not in socket.gethostname():
        raise RuntimeError("Numerical validation is restricted to Tianxuan Linux")
    if args.out.exists():
        raise RuntimeError("Preserve prior receipt")
    import torch
    from research.heterogeneous_kd.response import (
        build_targets, check_manifest, kd_loss, horizontal_flip, pair_iou, NativeCriterionWithKD)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    started = time.monotonic()
    assert not torch.cuda.is_initialized()
    gt = torch.tensor([[.1, .1, .4, .4], [.6, .6, .9, .9]])
    labels = torch.tensor([0, 1])
    probability = torch.full((2, 12), .01)
    probability[0, 0], probability[1, 1] = .8, .85
    teachers = [dict(family=f, boxes=gt.clone(), labels=labels, scores=torch.tensor([.8, .85]), instance_ids=[0,1],
                     class_probs=probability.clone().requires_grad_()) for f in ("RF", "LT", "C4")]
    target = build_targets(gt, labels, teachers)
    assert all(t is not None and t["families"] == 3 for t in target)
    boxes = torch.tensor([[.08, .08, .38, .38], [.6, .6, .9, .9], [.0, .0, .1, .1]], requires_grad=True)
    logits = torch.zeros((3, 12), requires_grad=True)
    indices = (torch.tensor([0, 1]), torch.tensor([0, 1]))
    losses, detail = kd_loss(boxes, logits, gt, indices, target)
    assert detail == {"eligible": 2, "geometry": 1, "responses": 1}, detail
    total = sum(losses.values())
    total.backward()
    assert torch.isfinite(boxes.grad).all() and torch.isfinite(logits.grad).all()
    assert boxes.grad[0].norm() > 0 and boxes.grad[1:].abs().sum() == 0
    assert all(t["class_probs"].grad is None for t in teachers)
    assert logits.grad[0, 0] < 0 and logits.grad[1:].abs().sum() == 0
    # No dependence on equal query numbers across architectures.
    permutation = torch.tensor([2, 0, 1])
    reordered = boxes.detach()[permutation].requires_grad_()
    other_logits = logits.detach()[permutation].requires_grad_()
    other_indices = (torch.tensor([1, 2]), torch.tensor([0, 1]))
    other, other_detail = kd_loss(reordered, other_logits, gt, other_indices, target)
    assert other_detail == detail
    assert all(torch.equal(losses[k], other[k]) for k in losses)
    # The sole paired augmentation preserves IoU and reverses exactly.
    assert torch.allclose(horizontal_flip(horizontal_flip(gt)), gt)
    assert torch.allclose(pair_iou(gt, boxes.detach()), pair_iou(horizontal_flip(gt), horizontal_flip(boxes.detach())), atol=1e-6)
    mirrored_teachers = [dict(t, boxes=horizontal_flip(t["boxes"])) for t in teachers]
    mirrored = build_targets(horizontal_flip(gt), labels, mirrored_teachers)
    mirror_losses, mirror_detail = kd_loss(horizontal_flip(boxes.detach()).requires_grad_(),
                                          logits.detach().requires_grad_(), horizontal_flip(gt), indices, mirrored)
    assert mirror_detail == detail
    assert all(torch.allclose(losses[k], mirror_losses[k], atol=1e-6) for k in losses)
    # Sparse top-k scores must never silently become complete class responses.
    partial = build_targets(gt, labels, [{k:v for k,v in t.items() if k != "class_probs"} for t in teachers])
    no_response, no_response_detail = kd_loss(boxes.detach().requires_grad_(), logits.detach().requires_grad_(), gt, indices, partial)
    assert no_response_detail["responses"] == 0 and no_response["kd_class_conditional"] == 0
    # No KD when teacher is worse; GT has not been replaced by pseudo-labels.
    exact, exact_detail = kd_loss(gt.clone().requires_grad_(), logits[:2].detach().requires_grad_(), gt, indices, target)
    assert exact_detail["geometry"] == 0 and sum(exact.values()) == 0
    # Disagreement rejects supervision rather than averaging arbitrary identities.
    bad = copy.deepcopy(teachers)
    bad[-1]["boxes"] = torch.tensor([[.2, .1, .5, .4], [.7, .6, 1., .9]])
    rejected = build_targets(gt, labels, bad)
    assert all(t is None for t in rejected)
    try:
        build_targets(gt, labels, [teachers[0], teachers[0]])
    except ValueError:
        pass
    else:
        raise AssertionError("Duplicate family vote accepted")
    try:
        build_targets(gt, labels, [dict(teachers[0], instance_ids=[0,0]), teachers[1]])
    except ValueError:
        pass
    else:
        raise AssertionError("Repeated native query accepted")
    stems = [f"train_{i}" for i in range(1400)]
    manifest = dict(split="Train1400", stems=stems, checkpoint_sha256="a"*64, family="RF",
                    coordinate_contract="original_image_normalized_xyxy", annotation_sha256="b"*64,
                    class_order=list(range(12)), fields=["boxes", "labels", "scores"], preprocessing="RGB1024")
    check_manifest(manifest, stems, "c"*64, {"DEIMv2"}, list(range(12)), "b"*64)
    failures = 0
    for contaminated in (dict(manifest, split="H600"), dict(manifest, split="Test1000"),
                         dict(manifest, checkpoint_sha256="c"*64), dict(manifest, family="DEIMv2"),
                         dict(manifest, stems=stems[:-1]), dict(manifest, class_order=list(reversed(range(12)))),
                         dict(manifest, annotation_sha256="d"*64)):
        try:
            check_manifest(contaminated, stems, "c"*64, {"DEIMv2"}, list(range(12)), "b"*64)
        except ValueError:
            failures += 1
    assert failures == 7
    class NativeStub(torch.nn.Module):
        def matcher(self, out, targets, epoch):
            return {"indices": [indices]}
        def forward(self, out, targets, epoch, **kwargs):
            return {"native_sentinel": out["pred_logits"].square().sum()+.125}
    xy = boxes.detach()
    cx = torch.cat([(xy[:, :2]+xy[:, 2:])/2, xy[:, 2:]-xy[:, :2]], -1)
    gt_cx = torch.cat([(gt[:, :2]+gt[:, 2:])/2, gt[:, 2:]-gt[:, :2]], -1)
    out = dict(pred_boxes=cx[None].requires_grad_(), pred_logits=logits.detach()[None].requires_grad_())
    native_targets = [dict(boxes=gt_cx, labels=labels)]
    before = {k:v.detach().clone() for k,v in out.items()}
    native = NativeStub()
    baseline = native(out, native_targets, epoch=100)
    off = NativeCriterionWithKD(native, 0, 0, 0)(out, native_targets, [target])
    assert baseline.keys() == off.keys() and all(torch.equal(baseline[k], off[k]) for k in baseline)
    wrapped = NativeCriterionWithKD(native)(out, native_targets, [target])
    assert torch.equal(wrapped["native_sentinel"], baseline["native_sentinel"])
    assert all(torch.equal(out[k].detach(), before[k]) for k in out)
    sum(wrapped.values()).backward()
    assert torch.isfinite(out["pred_boxes"].grad).all()
    assert not torch.cuda.is_initialized()
    receipt = dict(status="passed", scope="synthetic CPU tensor contracts, not native detector/GPU/efficacy admission",
                   host=socket.gethostname(), torch=torch.__version__, cuda_initialized=False,
                   seconds=time.monotonic()-started, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   contracts=["GT instance bridge/query permutation", "teacher detach", "finite useful gradients",
                              "teacher-better gating", "box-space gradient agreement", "GT target not replaced",
                              "flip consistency", "disagreement rejection", "one family one vote", "native query dedup required",
                              "missing full responses is geometry only", "H600/Test/self/family/incomplete rejection",
                              "stub native-loss passthrough/zero-KD equality/nonmutating integration seam"],
                   selected=detail, losses={k:float(v.detach()) for k,v in losses.items()},
                   sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                           (Path(__file__), Path(__file__).with_name("response.py"))})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2)+"\n")
    print(json.dumps({"status":"passed", "receipt":str(args.out), "seconds":receipt["seconds"]}))


if __name__ == "__main__":
    main()
