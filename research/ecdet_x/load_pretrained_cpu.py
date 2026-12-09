#!/usr/bin/env python3
"""Construct the fixed 1024 ECDet-X model and strictly load its official body."""
from __future__ import annotations

import argparse
import hashlib
import json
import socket
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--source-patch-receipt", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    receipt = {"status": "failed", "stage": "official_weight_cpu_load",
               "host": socket.gethostname(), "device": "cpu", "errors": []}
    try:
        source = args.source_root.resolve(strict=True)
        if not (source / "engine/core/yaml_config.py").is_file():
            raise FileNotFoundError(f"wrong EdgeCrafter source root: {source}")
        sys.path.insert(0, str(source))
        import torch
        from engine.core import YAMLConfig
        from admission_core import data_contract
        from pretrained_init import initialize_fresh_solver
        from train_admission import verify_raw_loss_guard

        if torch.cuda.is_initialized():
            raise RuntimeError("CUDA initialized before CPU-only load audit")
        config = args.config.resolve(strict=True)
        source_patch_receipt = args.source_patch_receipt.resolve(strict=True)
        checkpoint = args.checkpoint.resolve(strict=True)
        raw_loss_guard = verify_raw_loss_guard(source, source_patch_receipt)
        cfg = YAMLConfig(str(config), device="cpu", output_dir=str(output.parent / "cpu-model"),
                         resume=None, tuning=None)
        contract = data_contract(cfg, source)
        if cfg.yaml_cfg.get("num_classes") != 12 or cfg.yaml_cfg.get("remap_mscoco_category") is not False:
            raise ValueError("effective model config must keep 12 MMD classes and disable COCO remapping")
        model = cfg.model.cpu()
        ema = cfg.ema
        optimizer = cfg.optimizer
        if torch.cuda.is_initialized():
            raise RuntimeError("model construction initialized CUDA")
        cpu_solver = SimpleNamespace(model=model, ema=ema, optimizer=optimizer)
        init = initialize_fresh_solver(cpu_solver, checkpoint)
        if torch.cuda.is_initialized():
            raise RuntimeError("official checkpoint load initialized CUDA")
        receipt.update({
            "status": "passed", "source_root": str(source), "config": str(config),
            "config_sha256": sha256(config), "checkpoint": str(checkpoint),
            "checkpoint_sha256": sha256(checkpoint), "checkpoint_bytes": checkpoint.stat().st_size,
            "effective_num_classes": cfg.yaml_cfg.get("num_classes"),
            "remap_mscoco_category": cfg.yaml_cfg.get("remap_mscoco_category"),
            "effective_eval_spatial_size": cfg.yaml_cfg.get("eval_spatial_size"),
            "data_contract": contract, "initialization": init,
            "source_patch_receipt": str(source_patch_receipt),
            "raw_loss_guard": raw_loss_guard,
            "cuda_initialized": False,
        })
    except Exception as exc:
        receipt["errors"].append({"type": type(exc).__name__, "message": str(exc),
                                  "traceback": traceback.format_exc()})
    output.write_text(json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                      encoding="utf-8")
    print(json.dumps({"status": receipt["status"], "output": str(output),
                      "errors": receipt["errors"]}, ensure_ascii=False))
    return 0 if receipt["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
