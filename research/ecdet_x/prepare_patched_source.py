#!/usr/bin/env python3
"""Stage the pinned EdgeCrafter package with safe FP32 criterion arithmetic.

The upstream criterion currently applies ``nan_to_num`` to every loss before
returning it.  This isolated copy replaces only that exact line with a finite
check so training admission cannot mistake a sanitized NaN for a valid loss.
Floating-point model outputs are also recursively promoted to FP32 at the
criterion entry, preserving autograd and leaving targets/metadata untouched.
The verified source archive and extracted upstream tree remain untouched.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time
import textwrap
from typing import Any
from zipfile import ZipFile


SOURCE_COMMIT = "d8752b75c9beaecfcdd0e5cd207bae3b6946ae23"
SOURCE_ARCHIVE_BYTES = 1_018_958
SOURCE_ARCHIVE_SHA256 = "a993e375964d476c61cddd81e5ac6cfe233b2b75b6b86a98d97ce4e50cc8606a"
PATCH_ID = "ecdet-fp32-criterion-and-raw-loss-fail-closed-v2"
NEEDLE = (
    b"        losses = {k:torch.nan_to_num(v, nan=0.0) for k, v in losses.items()}\n"
)
CRITERION_CLASS_NEEDLE = b"@register()\nclass ECCriterion(nn.Module):\n"
CRITERION_CLASS_REPLACEMENT = b'''def _mmd_criterion_outputs_fp32(value):
    """Promote floating detector outputs for stable criterion arithmetic."""
    if torch.is_tensor(value):
        if value.is_floating_point() and value.dtype != torch.float32:
            return value.float()
        return value
    if isinstance(value, dict):
        return {key: _mmd_criterion_outputs_fp32(child) for key, child in value.items()}
    if isinstance(value, list):
        return [_mmd_criterion_outputs_fp32(child) for child in value]
    if isinstance(value, tuple):
        children = tuple(_mmd_criterion_outputs_fp32(child) for child in value)
        if hasattr(value, "_fields"):
            return type(value)(*children)
        return children
    return value


@register()
class ECCriterion(nn.Module):
'''
CRITERION_FORWARD_NEEDLE = (
    b"        outputs_without_aux = {k: v for k, v in outputs.items() if 'aux' not in k}\n"
)
CRITERION_FORWARD_REPLACEMENT = (
    b"        # Keep FP16/BF16 model execution while making all loss and matcher arithmetic FP32.\n"
    b"        outputs = _mmd_criterion_outputs_fp32(outputs)\n"
    + CRITERION_FORWARD_NEEDLE
)
REPLACEMENT = b"""        # MMD fail-closed loss check: inspect raw values before upstream sanitization.
        nonfinite_losses = [name for name, value in losses.items()
                            if not torch.isfinite(value).all()]
        if nonfinite_losses:
            raise FloatingPointError(
                f\"non-finite raw ECDet criterion losses before sanitization: {nonfinite_losses}\"
            )
"""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_archive_matches_extraction(source: Path, archive: Path) -> dict[str, Any]:
    prefix = f"EdgeCrafter-{SOURCE_COMMIT}/ecdetseg/"
    with ZipFile(archive) as bundle:
        archived = {name[len(prefix):]: name for name in bundle.namelist()
                    if name.startswith(prefix) and not name.endswith("/")}
        local = {}
        for path in source.rglob("*"):
            if "__pycache__" in path.parts or path.suffix == ".pyc":
                continue
            if path.is_symlink():
                raise ValueError(f"unexpected symlink in extracted source: {path}")
            if path.is_file():
                local[path.relative_to(source).as_posix()] = path
        if set(local) != set(archived):
            raise ValueError(
                "extracted EdgeCrafter file set differs from authenticated archive: "
                f"local_only={sorted(set(local)-set(archived) )[:10]}, "
                f"archive_only={sorted(set(archived)-set(local))[:10]}"
            )
        mismatches = []
        for relative, path in local.items():
            with bundle.open(archived[relative]) as stream:
                digest = hashlib.sha256()
                for block in iter(lambda: stream.read(1 << 20), b""):
                    digest.update(block)
            if digest.hexdigest() != sha256(path):
                mismatches.append(relative)
                if len(mismatches) >= 10:
                    break
    if mismatches:
        raise ValueError(f"extracted source differs from archive members: {mismatches}")
    return {"exact_file_set": True, "member_count": len(local),
            "all_member_bytes_match_archive": True}


def validate_raw_loss_guard_snippet() -> dict[str, Any]:
    import torch

    function_source = "def guard(losses):\n" + textwrap.indent(
        textwrap.dedent(REPLACEMENT.decode("utf-8")), "    ") + "\n    return losses\n"
    namespace = {"torch": torch, "FloatingPointError": FloatingPointError}
    exec(compile(function_source, "<ecdet_raw_loss_guard>", "exec"), namespace)
    guard = namespace["guard"]
    finite = torch.tensor(1.25, dtype=torch.float32)
    finite_result = guard({"loss": finite})
    if finite_result["loss"] is not finite or float(finite_result["loss"]) != 1.25:
        raise RuntimeError("raw-loss guard changed a finite loss")
    anomalies = {}
    for name, value in (("nan", float("nan")), ("posinf", float("inf")),
                        ("neginf", float("-inf"))):
        try:
            guard({"loss": torch.tensor(value, dtype=torch.float32)})
        except FloatingPointError:
            anomalies[name] = "raised"
        else:
            raise RuntimeError(f"raw-loss guard did not reject {name}")
    return {"finite_value_preserved": True, "nonfinite_values_raise": anomalies,
            "torch_version": str(torch.__version__), "device": "cpu"}


def validate_fp32_criterion_patch() -> dict[str, Any]:
    """Prove nested output promotion, FP16 overflow prevention and gradient flow on CPU."""
    import torch

    helper_source = CRITERION_CLASS_REPLACEMENT.decode("utf-8").split(
        "@register()", 1)[0]
    namespace = {"torch": torch}
    exec(compile(helper_source, "<ecdet_criterion_fp32_helper>", "exec"), namespace)
    cast_tree = namespace["_mmd_criterion_outputs_fp32"]

    prediction = torch.ones((2, 300, 4, 33), dtype=torch.float16, requires_grad=True)
    teacher = prediction.detach().clone()
    labels = torch.tensor([1, 2], dtype=torch.int64)
    validity = torch.tensor([True, False], dtype=torch.bool)
    raw = {"pred_corners": prediction, "teacher_corners": teacher,
           "labels": labels, "validity": validity,
           "nested": [{"aux_logits": prediction.detach()}]}
    converted = cast_tree(raw)

    half_sum = prediction.detach().sum()
    fp32_sum = prediction.detach().float().sum()
    half_zero = half_sum * 0
    fp32_zero = converted["pred_corners"].sum() * 0
    if torch.isfinite(half_zero).item():
        raise RuntimeError("CPU FP16 reproducer did not expose the half reduction overflow")
    if not torch.isfinite(fp32_zero).item() or float(fp32_zero.item()) != 0.0:
        raise RuntimeError("FP32 criterion promotion did not make the equal-teacher zero term finite")
    if converted["pred_corners"].dtype != torch.float32 or converted["nested"][0]["aux_logits"].dtype != torch.float32:
        raise RuntimeError("nested floating criterion outputs were not promoted to FP32")
    if converted["labels"] is not labels or converted["validity"] is not validity:
        raise RuntimeError("integer/bool criterion metadata was changed")
    if not torch.equal(converted["pred_corners"], converted["teacher_corners"]):
        raise RuntimeError("FP32 promotion changed equal teacher/prediction values")
    fp32_zero.backward()
    if prediction.grad is None or not torch.isfinite(prediction.grad).all().item():
        raise RuntimeError("FP32 criterion promotion did not preserve finite autograd")
    if torch.count_nonzero(prediction.grad).item() != 0:
        raise RuntimeError("equal-teacher DDF zero term produced nonzero gradients")
    if not torch.isfinite(fp32_sum).item():
        raise RuntimeError("FP32 control reduction should be finite")

    return {
        "status": "passed", "device": "cpu", "torch_version": str(torch.__version__),
        "input_dtype": str(prediction.dtype), "input_shape": list(prediction.shape),
        "equal_teacher_corners": True, "half_reduction_finite": bool(torch.isfinite(half_sum).item()),
        "half_zero_term_finite": bool(torch.isfinite(half_zero).item()),
        "fp32_reduction_value": float(fp32_sum.item()),
        "fp32_zero_term_finite": bool(torch.isfinite(fp32_zero).item()),
        "promoted_nested_floating_outputs": True,
        "integer_and_bool_metadata_preserved_by_identity": True,
        "autograd_back_to_fp16_input": True,
        "zero_term_gradient_finite_and_zero": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True,
                        help="Extracted pinned ecdetseg package root")
    parser.add_argument("--source-archive", type=Path, required=True,
                        help="SHA-verified official source archive")
    parser.add_argument("--output-root", type=Path, required=True,
                        help="New isolated directory for the guarded source copy")
    args = parser.parse_args()

    source = args.source_root.resolve(strict=True)
    archive = args.source_archive.resolve(strict=True)
    output = args.output_root.resolve()
    if source.name != "ecdetseg" or source.parent.name != f"EdgeCrafter-{SOURCE_COMMIT}":
        raise ValueError(f"source path is not the pinned extracted package: {source}")
    if archive.stat().st_size != SOURCE_ARCHIVE_BYTES or sha256(archive) != SOURCE_ARCHIVE_SHA256:
        raise ValueError("EdgeCrafter archive size/SHA does not match the fixed source identity")
    archive_match = verify_archive_matches_extraction(source, archive)
    loss_guard_validation = validate_raw_loss_guard_snippet()
    fp32_criterion_validation = validate_fp32_criterion_patch()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite source stage: {output}")
    criterion = source / "engine/edgecrafter/criterion.py"
    if not criterion.is_file():
        raise FileNotFoundError(criterion)
    original = criterion.read_bytes()
    if (original.count(NEEDLE) != 1 or original.count(CRITERION_CLASS_NEEDLE) != 1
            or original.count(CRITERION_FORWARD_NEEDLE) != 1
            or b"MMD fail-closed loss check" in original
            or b"_mmd_criterion_outputs_fp32" in original):
        raise ValueError("pinned criterion does not match the exact upstream patch sites")

    output.mkdir(parents=True, exist_ok=False)
    staged_source = output / "ecdetseg"
    shutil.copytree(source, staged_source)
    staged_criterion = staged_source / "engine/edgecrafter/criterion.py"
    staged_original = staged_criterion.read_bytes()
    if staged_original != original:
        raise RuntimeError("criterion changed while staging the isolated source copy")
    patched = staged_original.replace(CRITERION_CLASS_NEEDLE,
                                      CRITERION_CLASS_REPLACEMENT, 1)
    patched = patched.replace(CRITERION_FORWARD_NEEDLE,
                              CRITERION_FORWARD_REPLACEMENT, 1)
    patched = patched.replace(NEEDLE, REPLACEMENT, 1)
    temporary = staged_criterion.with_suffix(".py.tmp")
    temporary.write_bytes(patched)
    temporary.replace(staged_criterion)
    final_source = staged_criterion.read_bytes()
    if (NEEDLE in final_source or final_source.count(b"MMD fail-closed loss check") != 1
            or final_source.count(b"torch.isfinite(value).all()") != 1
            or final_source.count(b"_mmd_criterion_outputs_fp32(outputs)") != 1
            or final_source.count(b"def _mmd_criterion_outputs_fp32(value):") != 1):
        raise RuntimeError("guarded criterion postcondition failed")

    receipt = {
        "status": "passed",
        "stage": "prepare_isolated_edgecrafter_source",
        "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_commit": SOURCE_COMMIT,
        "source_archive": str(archive),
        "source_archive_bytes": archive.stat().st_size,
        "source_archive_sha256": sha256(archive),
        "upstream_source_root": str(source),
        "archive_extraction_identity": archive_match,
        "upstream_criterion_sha256": hashlib.sha256(original).hexdigest(),
        "patched_source_root": str(staged_source),
        "patched_criterion_sha256": hashlib.sha256(final_source).hexdigest(),
        "patch_id": PATCH_ID,
        "exact_replacements": 3,
        "change": "replace criterion loss nan_to_num with a pre-return finite check and recursively promote floating criterion outputs to FP32",
        "raw_loss_guard_cpu_validation": loss_guard_validation,
        "fp32_criterion_cpu_validation": fp32_criterion_validation,
        "upstream_tree_modified": False,
    }
    (output / "prepare_source_receipt.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"status": receipt["status"], "source": str(staged_source),
                      "receipt": str(output / "prepare_source_receipt.json")},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
