"""Bounded CPU preflight of the minimal RPSB bridge on the R38 RGB mother.

No data loader, optimizer, optimizer step, CUDA execution, or test-set access.
The only forward inputs are deterministic synthetic 128x128 RGB/IR tensors.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import socket
import sys
from time import perf_counter
from pathlib import PurePosixPath
from zipfile import ZipFile

import torch
import torch.nn.functional as F


CHECKPOINT_REL = Path("runs/ops/r38-c3/train/final100-ema.pth")
CONFIG_REL = Path("runs/ops/r38-c3/train/effective_config.yml")
COMPLETE_REL = Path("runs/ops/r38-c3/train/complete.json")
EXPECTED_CHECKPOINT_SHA256 = "cb8e887c7579c86ac440701591efd98abe182de867f286fae692eb06d43841be"
SOURCE_REL = Path("runs/ops/r15-research/deimv2/DEIMv2-f005f50ce565e63f6c298feccb51901a98c3d035")
SOURCE_ARCHIVE_REL = SOURCE_REL.with_suffix(".zip")
EXPECTED_SOURCE_ARCHIVE_SHA256 = "cb9ad7c72b25ab22388c30631ded5a2ffaf54e897bdd421777d3a482923e5a9e"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tensor_digest(module: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(value.shape)).encode("ascii"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def verify_and_copy_source(root: Path, original: Path, archive: Path, out: Path) -> Path:
    """Extract only authenticated archive members, then patch the isolated copy."""
    prefix = original.name + "/"
    staged = out / "source" / original.name
    staged.parent.mkdir(parents=True, exist_ok=True)
    staged.mkdir()
    checked = 0
    with ZipFile(archive) as bundle:
        for entry in bundle.infolist():
            if entry.is_dir():
                continue
            if not entry.filename.startswith(prefix):
                raise RuntimeError("Unexpected root in pinned DEIMv2 source archive")
            rel = PurePosixPath(entry.filename[len(prefix):])
            if rel.is_absolute() or not rel.parts or ".." in rel.parts or "\\" in str(rel):
                raise RuntimeError("Unsafe path in pinned DEIMv2 source archive")
            dest = staged.joinpath(*rel.parts)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(bundle.read(entry))
            checked += 1
    if checked == 0:
        raise RuntimeError("Pinned DEIMv2 source archive is empty")
    patch = root / "runs/ops/r38-round8-production/incoming/block.py"
    if not patch.is_file():
        raise FileNotFoundError("R46/R47 DINOv3 torch._dynamo compatibility snapshot missing: " + str(patch))
    from r32_route2_export import server_patch
    receipt = server_patch("R7", staged, patch,
                           "engine/backbone/dinov3/layers/block.py",
                           "d8b1419414ead3f652dd35763005befb121e9cc374925876e81ded34d9f3f0fe")
    (out / "source_patch.json").write_text(json.dumps({
        "archive_sha256": EXPECTED_SOURCE_ARCHIVE_SHA256,
        "archive_files_extracted": checked,
        "patched_copy_only": True,
        "patch": receipt,
        "original_source_modified": False,
    }, indent=2) + "\n", encoding="utf-8")
    return staged


def install_unused_evaluator_alias(out: Path) -> dict:
    """Satisfy an upstream eager import without installing its unused evaluator."""
    import importlib.util
    if importlib.util.find_spec("faster_coco_eval") is not None:
        return {"alias_installed": False, "reason": "faster_coco_eval already available"}
    import types
    import pycocotools.mask
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    compat = types.ModuleType("faster_coco_eval")
    compat.__path__ = []
    compat.COCO = COCO
    compat.COCOeval_faster = COCOeval
    compat.init_as_pycocotools = lambda: None
    core = types.ModuleType("faster_coco_eval.core")
    core.__path__ = []
    core.mask = pycocotools.mask
    sys.modules.update({
        "faster_coco_eval": compat,
        "faster_coco_eval.core": core,
        "faster_coco_eval.core.mask": pycocotools.mask,
    })
    receipt = {"alias_installed": True,
               "purpose": "existing pycocotools symbols for unused eager imports only",
               "evaluator_instantiated": False, "dependency_installs": 0}
    (out / "import_compat.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def normalized(image: torch.Tensor) -> torch.Tensor:
    mean = image.new_tensor((.485, .456, .406)).view(1, 3, 1, 1)
    std = image.new_tensor((.229, .224, .225)).view(1, 3, 1, 1)
    return (image - mean) / std


def flatten_outputs(value):
    if isinstance(value, torch.Tensor):
        return [value]
    if isinstance(value, dict):
        return [tensor for item in value.values() for tensor in flatten_outputs(item)]
    if isinstance(value, (tuple, list)):
        return [tensor for item in value for tensor in flatten_outputs(item)]
    return []


def run(args) -> dict:
    root = args.root.resolve(strict=True)
    if not sys.platform.startswith("linux") or socket.gethostname() != "luqie-TX-linux":
        raise RuntimeError("RPSB CPU admission is restricted to Tianxuan Linux")
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in ("", "-1"):
        raise RuntimeError("CPU preflight requires CUDA_VISIBLE_DEVICES empty or -1")
    if torch.cuda.is_initialized() or torch.cuda.is_available():
        raise RuntimeError("CUDA was initialized before RPSB preflight")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(4701)
    sys.path.insert(0, str(root))

    checkpoint = root / CHECKPOINT_REL
    config_path = root / CONFIG_REL
    complete_path = root / COMPLETE_REL
    source = root / SOURCE_REL
    archive = root / SOURCE_ARCHIVE_REL
    for required in (checkpoint, config_path, complete_path, source / "engine/__init__.py", archive):
        if not required.is_file():
            raise FileNotFoundError(required)
    mother_sha = sha256(checkpoint)
    if mother_sha != EXPECTED_CHECKPOINT_SHA256:
        raise RuntimeError(f"R38 RGB mother checkpoint SHA differs: {mother_sha}")
    source_sha = sha256(archive)
    if source_sha != EXPECTED_SOURCE_ARCHIVE_SHA256:
        raise RuntimeError(f"DEIMv2 source archive SHA differs: {source_sha}")

    complete = json.loads(complete_path.read_bytes())
    if complete.get("ema_sha256") != mother_sha or complete.get("epochs") != 100:
        raise RuntimeError("R38 Final100 receipt does not bind the selected RGB mother")
    identity = complete.get("identity", {})
    if identity.get("training_images") != 1400 or identity.get("checkpoint_epoch") != 100:
        raise RuntimeError("R38 mother is not the admitted 1400-image Final100 endpoint")

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    staged_source = verify_and_copy_source(root, source, archive, out)
    sys.path.insert(0, str(staged_source.resolve()))
    compatibility = install_unused_evaluator_alias(out)
    from engine.core import YAMLConfig
    from research.rpsb.model import RPSBSemanticBridge

    # Source provenance is the same pin used by the admitted RGB mother.
    cfg = YAMLConfig(str(config_path))
    model = cfg.model.cpu().eval()
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    ema_state = ckpt.get("ema", {}).get("module")
    if not isinstance(ema_state, dict):
        raise RuntimeError("R38 endpoint lacks an EMA module state")
    load_report = model.load_state_dict(ema_state, strict=True)
    if load_report.missing_keys or load_report.unexpected_keys:
        raise RuntimeError("R38 mother did not load strictly")
    del ckpt, ema_state

    # The mother is loaded with its original 1024 checkpoint/config contract.
    # For this synthetic small-shape control, use upstream's explicit dynamic
    # eval path for both encoder positions and decoder anchors. This changes no
    # model tensor or checkpoint buffer; decoder anchors are regenerated from
    # the observed stride-8/16/32 feature shapes.
    model.encoder.eval_spatial_size = None
    model.decoder.eval_spatial_size = None

    backbone = model.backbone
    trunk = backbone.dinov3
    cfg_backbone = cfg.yaml_cfg["DINOv3STAs"]
    taps = tuple(int(i) for i in cfg_backbone["interaction_indexes"])
    rgb_channels = tuple(int(layer.out_channels) for layer in backbone.convs)
    patch_size = int(trunk.patch_size)
    if len(taps) != 3 or len(rgb_channels) != 3 or patch_size != 16:
        raise RuntimeError("Mother DEIMv2 feature interface differs from three-scale DINOv3-S/S+ contract")
    if trunk.n_storage_tokens < 0 or len(trunk.blocks) <= max(taps):
        raise RuntimeError("DINOv3 tap/register-token interface is invalid")

    bridge = RPSBSemanticBridge(
        trunk=trunk, rgb_channels=rgb_channels, strides=(8, 16, 32),
        max_shift_px=80, points=4, interaction_indexes=taps,
    ).cpu().eval()
    bridge_params = sum(p.numel() for p in bridge.parameters())
    mother_params = sum(p.numel() for p in model.parameters())
    shared_trunk_params = sum(p.numel() for p in trunk.parameters())
    if bridge.semantic.trunk is not trunk:
        raise RuntimeError("IR branch does not share the RGB DINOv3 trunk object")
    if any(p.requires_grad for p in trunk.parameters()):
        raise RuntimeError("Shared DINOv3 trunk was not frozen")
    if not all(p.requires_grad for p in bridge.semantic.ir_patch_embed.parameters()):
        raise RuntimeError("Copied IR patch embedding is not trainable")
    bridge_initial_sha = tensor_digest(bridge)

    # Image size128 keeps the test small while providing at least 300 multi-
    # scale anchor locations for the real DEIMv2 decoder (336 total).
    size = args.image_size
    if size < 128 or size % patch_size:
        raise ValueError("--image-size must be divisible by patch16 and at least128")
    anchor_locations = sum((size // stride) ** 2 for stride in (8, 16, 32))
    if anchor_locations < 300:
        raise ValueError("--image-size must provide at least300 dynamic decoder anchor locations")
    rgb = torch.rand((1, 3, size, size), dtype=torch.float32)
    ir = torch.rand((1, 3, size, size), dtype=torch.float32)
    rgb_norm = normalized(rgb)
    ir_norm = normalized(ir)

    stage_times = {}
    started = perf_counter()
    with torch.no_grad():
        rgb_features = backbone(rgb_norm)
    stage_times["rgb_backbone_seconds"] = perf_counter() - started
    if tuple(tuple(x.shape[-2:]) for x in rgb_features) != ((size // 8, size // 8),
                                                            (size // 16, size // 16),
                                                            (size // 32, size // 32)):
        raise RuntimeError("Actual RGB mother backbone scales differ")

    # Verify the IR path reproduces the stock shared trunk's semantic taps
    # when its copied patch embed receives identical normalized RGB pixels.
    started = perf_counter()
    with torch.no_grad():
        copied_semantic = bridge.semantic(ir_norm)
        stock = trunk.get_intermediate_layers(ir_norm, n=taps, return_class_token=True)
        grid_h, grid_w = size // patch_size, size // patch_size
        base = [
            pair[0].reshape(1, grid_h, grid_w, -1).permute(0, 3, 1, 2).contiguous()
            for pair in stock
        ]
        expected_semantic = [
            F.interpolate(feature, size=(size // (8 * 2**i), size // (8 * 2**i)),
                          mode="bilinear", align_corners=False)
            for i, feature in enumerate(base)
        ]
    tap_errors = [float((a - b).abs().max()) for a, b in zip(copied_semantic, expected_semantic)]
    if max(tap_errors) > 1e-6:
        raise RuntimeError(f"Shared DINOv3 layer/register handling differs: {tap_errors}")
    stage_times["shared_ir_trunk_seconds"] = perf_counter() - started

    before_sha = tensor_digest(model)
    started = perf_counter()
    with torch.no_grad():
        fused_zero = bridge(rgb_features, ir)
        reference = model.decoder(model.encoder(rgb_features))
        candidate = model.decoder(model.encoder(fused_zero))
    if not isinstance(reference, dict) or reference["pred_logits"].shape != (1, 300, 12) or \
            reference["pred_boxes"].shape != (1, 300, 4):
        raise RuntimeError("Dynamic small-shape decoder did not retain the mother output contract")
    feature_equal = [bool(torch.equal(a, b)) for a, b in zip(rgb_features, fused_zero)]
    flat_reference = flatten_outputs(reference)
    flat_candidate = flatten_outputs(candidate)
    candidate_equal = (len(flat_reference) == len(flat_candidate) and
                       all(torch.equal(a, b) for a, b in zip(flat_reference, flat_candidate)))
    if not all(feature_equal) or not candidate_equal:
        raise RuntimeError("Zero-residual RPSB differs from the RGB mother output")
    stage_times["zero_residual_head_seconds"] = perf_counter() - started

    # First backward at the true zero-residual initialization: the projection
    # should learn, while the IR patch path is expected to be gradient-shielded.
    bridge.zero_grad(set_to_none=True)
    started = perf_counter()
    zero_projection_out = bridge(rgb_features, ir)
    zero_projection_loss = sum(item.float().square().mean() for item in zero_projection_out)
    zero_projection_loss.backward()
    projection_grad_norm = sum(
        float(layer.proj.weight.grad.detach().norm())
        for layer in bridge.fusion if layer.proj.weight.grad is not None
    )
    zero_init_patch_grad = bridge.semantic.ir_patch_embed.proj.weight.grad
    zero_init_patch_grad_norm = (float(zero_init_patch_grad.detach().norm())
                                 if zero_init_patch_grad is not None else 0.0)
    if not torch.isfinite(torch.tensor(projection_grad_norm)) or projection_grad_norm <= 0:
        raise RuntimeError("Zero-initialized output projection did not receive a gradient")
    if zero_init_patch_grad_norm != 0.0:
        raise RuntimeError("IR patch gradient at zero residual should be shielded on this first backward")
    if sum(p.grad is not None for p in trunk.parameters()):
        raise RuntimeError("Frozen shared trunk received gradients at zero residual")

    # Separate semantic-only backward: a fixed, nonuniform probe avoids the
    # zero residual projection while leaving every model parameter untouched.
    bridge.zero_grad(set_to_none=True)
    started = perf_counter()
    semantic_maps = bridge.semantic(ir_norm)
    semantic_objective = torch.zeros((), dtype=torch.float32)
    for index, (feature, project) in enumerate(zip(semantic_maps, bridge.semantic_projection)):
        projected = project(feature)
        probe = torch.linspace(-.75, 1.0 + .1 * index, projected.numel(), dtype=projected.dtype)
        probe = probe.reshape_as(projected)
        semantic_objective = semantic_objective + (projected * probe).mean()
    semantic_objective.backward()
    patch_grad = bridge.semantic.ir_patch_embed.proj.weight.grad
    semantic_patch_grad_norm = float(patch_grad.detach().norm()) if patch_grad is not None else 0.0
    frozen_grads = sum(p.grad is not None for p in trunk.parameters())
    if not torch.isfinite(torch.tensor(semantic_patch_grad_norm)) or semantic_patch_grad_norm <= 0 or frozen_grads:
        raise RuntimeError("Frozen-trunk semantic-only patch-embedding gradient propagation failed")
    stage_times["forward_backward_seconds"] = perf_counter() - started
    bridge.zero_grad(set_to_none=True)

    with torch.no_grad():
        detached = bridge.semantic(ir_norm)
    no_grad_blocked = all(not item.requires_grad for item in detached)
    if not no_grad_blocked:
        raise RuntimeError("no_grad conflict control unexpectedly retained autograd")
    after_sha = tensor_digest(model)
    if before_sha != after_sha:
        raise RuntimeError("RPSB preflight changed RGB mother model tensor state")
    bridge_final_sha = tensor_digest(bridge)
    if bridge_initial_sha != bridge_final_sha:
        raise RuntimeError("RPSB preflight changed bridge parameter tensor state")
    if torch.cuda.is_initialized():
        raise RuntimeError("RPSB CPU preflight initialized CUDA")

    extra = bridge_params
    total_with_bridge = mother_params + extra
    return {
        "schema": "mmd-rpsb-cpu-preflight-v1",
        "passed": True,
        "device": "cpu",
        "cuda_initialized": False,
        "test_data": "deterministic synthetic RGB/IR tensors only",
        "image_size": [size, size],
        "runtime_shape_override": {
            "loaded_checkpoint_config": [1024, 1024],
            "encoder_eval_spatial_size_after_strict_load": None,
            "decoder_eval_spatial_size_after_strict_load": None,
            "reason": "exercise upstream dynamic positions/anchors at small synthetic CPU shape",
            "mother_state_changed": False,
        },
        "mother": {
            "checkpoint": str(CHECKPOINT_REL),
            "checkpoint_sha256": mother_sha,
            "effective_config_sha256": sha256(config_path),
            "model": "R38 DEIMv2-X RGB-only Final100 EMA",
            "training_images": 1400,
            "h600_training_overlap": False,
            "training_recipe_note": "R38 C3 includes fixed crop slots; not a plain full-image-only control",
            "full_checkpoint_tensor_sha256_before_after": before_sha,
            "model_parameters": mother_params,
        },
        "dinov3": {
            "name": cfg_backbone["name"],
            "embed_dim": int(trunk.embed_dim),
            "depth": len(trunk.blocks),
            "heads": int(trunk.blocks[0].attn.num_heads),
            "patch_size": patch_size,
            "storage_tokens_shared": int(trunk.n_storage_tokens),
            "interaction_indexes": list(taps),
            "feature_channels": list(rgb_channels),
            "shared_module_identity": bridge.semantic.trunk is trunk,
            "frozen_shared_trunk_parameters": shared_trunk_params,
            "tap_max_abs_error": tap_errors,
        },
        "bridge": {
            "extra_trainable_parameters": extra,
            "parameters_with_bridge": total_with_bridge,
            "relative_parameter_increase": extra / mother_params,
            "ir_patch_embed": "trainable copy initialized from the R38 MMD-updated RGB mother patch embed",
            "imagenet_normalization": "candidate assumption: apply RGB mean/std to unit-range 3-channel IR; validity derived pre-normalization",
            "strides": [8, 16, 32],
            "max_shift_px": 80,
            "points_per_scale": 4,
            "projection_bias": "W*sum(w*v*f)+b*sum(w*v)",
            "output_projection_zero_init": True,
            "gate_initial_bias": 2.0,
            "zero_residual_features_equal": feature_equal,
            "zero_residual_detector_outputs_equal": candidate_equal,
            "zero_projection_grad_norm": projection_grad_norm,
            "ir_patch_grad_norm_at_zero_projection": zero_init_patch_grad_norm,
            "zero_projection_patch_gradient_shielding_expected": True,
            "ir_patch_grad_norm_after_semantic_only_probe": semantic_patch_grad_norm,
            "shared_frozen_trunk_parameters_with_grad": frozen_grads,
            "no_grad_control_blocks_patch_gradient": no_grad_blocked,
            "optimizer_constructed_or_step": False,
            "mother_tensor_state_unchanged": before_sha == after_sha,
            "bridge_tensor_state_sha256_before_after": [bridge_initial_sha, bridge_final_sha],
            "bridge_tensor_state_unchanged": bridge_initial_sha == bridge_final_sha,
        },
        "resource": {
            "threads": args.threads,
            "max_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            "stage_seconds": stage_times,
        },
        "source": {
            "deimv2_commit": "f005f50ce565e63f6c298feccb51901a98c3d035",
            "deimv2_archive_sha256": source_sha,
            "pinned_source_files_verified": True,
            "runtime_compatibility": compatibility,
            "official_deimv2_license": "non-commercial DEIMv2 License; DINOv3 third-party terms apply separately",
        },
        "limitations": [
            "This is RPSB-minimal, not a reproduction of the complete Claude proposal.",
            "No real-image pipeline, training run, optimizer update, CUDA memory or throughput probe was performed.",
            "The DINOv3 trunk comes from the R38 MMD-trained RGB mother, not untouched self-supervised weights.",
            "The 8GB GPU admission remains unverified; CPU memory and synthetic 128x128 timings do not establish it.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=int(os.environ.get("R47_CPU_THREADS", "2")))
    parser.add_argument("--image-size", type=int, default=128)
    args = parser.parse_args()
    if args.threads < 1:
        raise ValueError("--threads must be positive")
    report = run(args)
    output_path = args.output / "preflight.json"
    tmp = output_path.with_suffix(output_path.suffix + ".tmp")
    tmp.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(output_path)
    print(json.dumps({"passed": report["passed"], "output": str(output_path),
                      "checkpoint_sha256": report["mother"]["checkpoint_sha256"],
                      "bridge_parameters": report["bridge"]["extra_trainable_parameters"]}, sort_keys=True))


if __name__ == "__main__":
    main()
