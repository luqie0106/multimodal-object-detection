"""CPU admission tests for tools/teammate/dfine_rgbir.py. NOT yet run (needs torch). Run: python -m pytest tests/test_dfine_rgbir.py -q"""

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "teammate"))
from dfine_rgbir import RGBIRFusion  # noqa: E402

CH = (16, 24, 32)  # small stand-in for the (512, 1024, 2048) backbone outputs


def feats(b=2, h=64):
    return [torch.randn(b, c, h // s, h // s) for c, s in zip(CH, (8, 16, 32))]


def make():
    return RGBIRFusion(rgb_channels=CH, ir_channels=(8, 8, 8), max_shift_px=(16, 16, 16))


def test_starts_equal_to_rgb_and_shapes_match():
    m, f = make(), feats()
    out = m(f, torch.rand(2, 3, 64, 64))
    assert all(torch.equal(a, b) for a, b in zip(out, f))


def test_gradient_reaches_ir_only_after_first_step():
    m, f, ir = make(), feats(), torch.rand(2, 3, 64, 64)
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    loss = sum(o.pow(2).mean() for o in m(f, ir))
    loss.backward()
    assert m.fuse[0].proj.weight.grad.abs().sum() > 0  # projection trains first
    assert m.ir.stem[0][0].weight.grad.abs().sum() == 0  # shielded by the zero projection on step 1
    opt.step()
    opt.zero_grad()
    sum(o.pow(2).mean() for o in m(f, ir)).backward()
    assert m.ir.stem[0][0].weight.grad.abs().sum() > 0  # real gradient path from step 2
    assert m.fuse[0].offset.weight.grad is not None


def test_black_border_masks_ir_contribution():
    m, f = make(), feats()
    for fz in m.fuse:  # make the IR contribution non-trivial
        torch.nn.init.normal_(fz.proj.weight, std=0.5)
    out_black = m(f, torch.zeros(2, 3, 64, 64))
    assert all(torch.allclose(a, b) for a, b in zip(out_black, f))


def test_state_dict_roundtrip():
    a, b = make(), make()
    for fz in a.fuse:
        torch.nn.init.normal_(fz.proj.weight, std=0.5)
    b.load_state_dict(a.state_dict())
    a.eval(), b.eval()
    f, ir = feats(), torch.rand(2, 3, 64, 64)
    assert all(torch.allclose(x, y) for x, y in zip(a(f, ir), b(f, ir)))


def test_sampling_points_are_not_symmetric():
    """Regression: identical init made the K points identical forever, so the softmax weights never got a gradient."""
    m, f, ir = make(), feats(), torch.rand(2, 3, 64, 64)
    bias = m.fuse[0].offset.bias.view(4, 2)
    assert len({tuple(r.tolist()) for r in bias}) == 4  # distinct directions
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    sum(o.pow(2).mean() for o in m(f, ir)).backward()
    opt.step()
    opt.zero_grad()
    sum(o.pow(2).mean() for o in m(f, ir)).backward()
    assert m.fuse[0].weight.weight.grad.abs().sum() > 0

