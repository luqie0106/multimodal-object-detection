"""Low-cost multi-step CPU check of the EMA BN reference against the real upstream ModelEMA.

Synthetic tiny BN module only; ModelEMA is the pinned DEIMv2 class staged from the verified
archive by the production helper. No model weights, data or CUDA. Comparisons are torch.equal.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile

ROOT = Path("/home/luqie/projects/mmd")
CODE_ROOT = Path(__file__).resolve().parents[2]


def run(root: Path = ROOT) -> dict:
    sys.path[:0] = [str(CODE_ROOT), str(root)]
    import torch
    import research.rpsb_detect_admission as base
    from research.rpsb.preflight import install_unused_evaluator_alias, verify_and_copy_source
    from research.heterogeneous_kd import train as K
    assert not torch.cuda.is_available() or not torch.cuda.is_initialized()
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        staged = verify_and_copy_source(root, root / base.SOURCE_REL, root / base.SOURCE_ARCHIVE_REL, out)
        sys.path.insert(0, str(staged.resolve()))
        install_unused_evaluator_alias(out)
        from engine.optim.ema import ModelEMA

        def make():
            torch.manual_seed(0)
            m = torch.nn.Sequential(torch.nn.Conv2d(3, 8, 3), torch.nn.BatchNorm2d(4096),
                                    torch.nn.Conv2d(8, 8, 1), torch.nn.BatchNorm2d(4096))
            for mod in m.modules():
                if isinstance(mod, torch.nn.BatchNorm2d):
                    mod.running_mean.copy_(torch.rand(4096) * 2 - 1)
                    mod.running_var.copy_(torch.rand(4096) * 3 + .01)
                    mod.num_batches_tracked.fill_(7)
            return m.eval()

        def step(student, ema, ref, change_student):
            if change_student:  # general formula coverage; production keeps student BN frozen
                # Increment depends only on (update index, key), so the restored branch and the
                # uninterrupted twin see identical student values regardless of global RNG use.
                with torch.no_grad():
                    for n, (k, v) in enumerate(K.bn_state(student).items()):
                        if v.dtype.is_floating_point:
                            gen = torch.Generator().manual_seed(1000 * int(ema.updates) + n)
                            v.add_(torch.rand(v.shape, generator=gen, dtype=v.dtype) * .01)
            ema.update(student)  # native
            K.ema_bn_reference_update(torch, ref, K.bn_state(student), ema.decay_fn(int(ema.updates)))

        report = {"cases": []}
        for changing in (False, True):
            student = make()
            ema = ModelEMA(student, decay=.999, warmups=200)
            ema.updates = 0
            initial = {k: v.detach().clone() for k, v in K.bn_state(student).items()}
            ref = {k: v.detach().clone() for k, v in K.bn_state(ema.module).items()}
            assert K.bn_exact(torch, initial, ref)
            decays = []
            for i in range(1, 6):
                step(student, ema, ref, changing)
                decays.append(ema.decay_fn(i))
                assert K.bn_exact(torch, ref, K.bn_state(ema.module)), f"reference != native EMA at update {i}"
                if not changing:
                    assert K.bn_exact(torch, initial, K.bn_state(student))
            assert len(set(decays)) == 5, "decay must be dynamic across updates"
            # Precondition that makes the original failure observable: EMA BN != initial BN bitwise.
            assert not K.bn_exact(torch, initial, K.bn_state(ema.module)), "fixture shows no EMA rounding drift"
            # save -> restore into a fresh native EMA, exact checks, then continue.
            path = Path(tmp) / f"ckpt-{changing}.pt"
            torch.save({"ema": ema.state_dict(), "ema_updates": int(ema.updates), "initial": initial,
                        "ref": {k: v.cpu().clone() for k, v in ref.items()}, "student": student.state_dict(),
                        "ref_updates": int(ema.updates)}, path)
            state = torch.load(path, map_location="cpu", weights_only=False)
            student2 = make()
            student2.load_state_dict(state["student"], strict=True)
            ema2 = ModelEMA(student2, decay=.999, warmups=200)
            ema2.load_state_dict(state["ema"], strict=True)
            ema2.updates = int(state["ema_updates"])
            student_initial = initial if not changing else {k: v for k, v in K.bn_state(student2).items()}
            K.verify_ema_bn_resume(torch, student_initial, state["ref"], state["ref_updates"], ema2.updates,
                                   K.bn_state(student2), K.bn_state(ema2.module))
            refused = []
            # Negative controls: each masking attempt must be refused.
            bad = {k: v.clone() for k, v in state["ref"].items()}
            key = next(k for k, v in bad.items() if v.dtype.is_floating_point)
            bad[key].view(-1)[0] = torch.nextafter(bad[key].view(-1)[0], torch.tensor(float("inf")))
            fresh = {k: v.clone() for k, v in student_initial.items()}  # re-initialised reference
            for label, args in (
                    ("one-ulp-tampered-reference", (student_initial, bad, state["ref_updates"], ema2.updates)),
                    ("reinitialised-reference", (student_initial, fresh, state["ref_updates"], ema2.updates)),
                    ("wrong-reference-update-count", (student_initial, state["ref"], state["ref_updates"] - 1,
                                                      ema2.updates))):
                try:
                    K.verify_ema_bn_resume(torch, args[0], args[1], args[2], args[3],
                                           K.bn_state(student2), K.bn_state(ema2.module))
                except ValueError:
                    refused.append(label)
                else:
                    raise AssertionError(f"{label} was accepted")
            assert len(refused) == 3
            ref2 = {k: v.clone() for k, v in state["ref"].items()}
            for _ in range(3):
                step(student2, ema2, ref2, changing)
                assert K.bn_exact(torch, ref2, K.bn_state(ema2.module)), "post-restore reference != native EMA"
            # Uninterrupted twin must be bit-identical to the restored continuation.
            for _ in range(3):
                step(student, ema, ref, changing)
            assert K.bn_exact(torch, K.bn_state(ema.module), K.bn_state(ema2.module))
            assert K.bn_exact(torch, ref, ref2)
            report["cases"].append({"student_bn_changing": changing, "updates_checked": int(ema2.updates),
                                    "decays_first5": decays, "refused_controls": refused})
    report["passed"] = True
    report["cuda_initialized"] = bool(torch.cuda.is_available() and torch.cuda.is_initialized())
    return report


if __name__ == "__main__":
    print(json.dumps(run()))
