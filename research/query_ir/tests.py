"""Bounded CPU numerical tests; run on tx, never on the control Mac."""
from __future__ import annotations

from research.query_ir.runtime import tx_only


def run_tests():
    tx_only()
    import torch
    import torch.nn.functional as F
    from research.query_ir.model import HeadConfig, QueryResidual
    torch.manual_seed(17)
    c = HeadConfig(feature_dim=16, query_dim=12, width=16, heads=4, grid=3, corners=True)
    head = QueryResidual(c)
    q = torch.randn(2, 5, 12)
    boxes = torch.tensor([.5,.5,.2,.2]).expand(2,5,4).clone()
    tap = torch.randn(2,16,8,8)
    valid = torch.ones(2,1,128,128)
    result = head(q, boxes, tap, valid, (128,128))
    assert torch.count_nonzero(result["delta_logits"]) == 0
    assert torch.count_nonzero(result["delta_corners"]) == 0
    assert result["accepted"].min() > 0
    # Reject all input positions after heads have learned nonzero biases.
    with torch.no_grad():
        head.class_residual.bias.fill_(2)
        head.corner_residual.bias.fill_(3)
    absent = head(q, boxes, tap, torch.zeros_like(valid), (128,128))
    assert torch.equal(absent["null_probability"], torch.ones_like(absent["null_probability"]))
    assert torch.count_nonzero(absent["delta_logits"]) == 0
    assert torch.count_nonzero(absent["delta_corners"]) == 0
    assert not absent["aux_valid"].any()
    assert all(torch.isfinite(absent[k]).all() for k in ("delta_logits","aux_logits","delta_corners"))
    # Deliberately close fusion while retaining valid IR: weak learning must
    # reach the independent projection/classifier, irrespective of null.
    head.zero_grad(set_to_none=True)
    with torch.no_grad():
        head.null_logit.fill_(100)
    closed = head(q, boxes, tap, valid, (128,128))
    F.binary_cross_entropy_with_logits(closed["aux_logits"], torch.ones_like(closed["aux_logits"])).backward()
    assert head.project.weight.grad.norm() > 0
    assert head.aux_classifier.weight.grad.norm() > 0
    assert head.query[1].weight.grad is None
    # Auxiliary labels cannot leak through the RGB query: changing q alone
    # must leave independent logits exactly unchanged.
    other = head(q+100, boxes, tap, valid, (128,128))
    assert torch.equal(closed["aux_logits"], other["aux_logits"])
    # Nonzero trained output should respond to content, not only capacity/bias.
    with torch.no_grad():
        head.null_logit.zero_()
        head.class_residual.weight.normal_()
    real = head(q, boxes, tap, valid, (128,128))
    shuffled = head(q, boxes, tap.flip(0), valid, (128,128))
    assert not torch.allclose(real["delta_logits"], shuffled["delta_logits"])
    assert torch.isfinite(real["delta_logits"]).all()
    return {"zero_initialization": True, "invalid_mask_no_bias_leak": True,
            "aux_gradient_bypasses_null": True, "aux_independent_of_rgb_query": True,
            "content_response_after_learning": True}


if __name__ == "__main__":
    tx_only()
    import torch
    import json
    torch.set_num_threads(2)
    print(json.dumps(run_tests(), indent=2))
