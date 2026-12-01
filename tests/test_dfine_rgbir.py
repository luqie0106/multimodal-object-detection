"""CPU admission tests for tools/teammate/dfine_rgbir.py. NOT yet run (needs torch). Run: python -m pytest tests/test_dfine_rgbir.py -q"""

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "teammate"))
from dfine_rgbir import RGBIRFusion, ScaleFusion  # noqa: E402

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


def test_validity_is_read_at_the_sampled_position():
    """Regression for the mask/offset inconsistency: with a +2 cell offset, an RGB cell whose sample lands in the invalid half must get
    nothing, while an RGB cell that is itself in the invalid half but samples valid IR keeps its contribution."""
    f = ScaleFusion(c_rgb=4, c_ir=4, stride=8, max_shift_px=16, points=1)
    with torch.no_grad():
        f.offset.bias.copy_(torch.tensor([20.0, 0.0]))  # tanh -> +1 -> +2 cells in x, 0 in y
        f.proj.weight.copy_(torch.eye(4).view(4, 4, 1, 1))
        f.gate.bias.fill_(20.0)  # gate ~ 1
    f_rgb, f_ir = torch.zeros(1, 4, 8, 8), torch.ones(1, 4, 8, 8)
    valid = torch.zeros(1, 1, 8, 8)
    valid[..., :4] = 1  # IR valid on the left half only
    out = f(f_rgb, f_ir, valid)[0, 0, 0]  # channel 0, row 0, columns 0..7
    assert out[:2].min() > 0.9  # sample at x+2 in 2..3 -> valid
    assert out[2:].abs().max() < 1e-6  # sample at x+2 >= 4 -> invalid (incl. out of image), even for RGB cells 2..3 that are themselves valid

