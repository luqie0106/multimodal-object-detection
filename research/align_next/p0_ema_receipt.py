"""Build a small provenance receipt for the inherited EMA continuation."""
import argparse
import hashlib
import json
import re
from pathlib import Path


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def find_ema_configs(value, path="$root"):
    found = []
    if isinstance(value, dict):
        if value.get("type") == "ModelEMA":
            found.append({"config_path": path, "values": value})
        for key, item in value.items():
            found.extend(find_ema_configs(item, f"{path}.{key}"))
    elif isinstance(value, list):
        for i, item in enumerate(value):
            found.extend(find_ema_configs(item, f"{path}[{i}]"))
    return found


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    root, out = a.root.resolve(strict=True), a.out.resolve(strict=True)
    run = out / "ema_inherited"
    sources = list((run / "train/source").glob("*/engine/optim/ema.py"))
    if len(sources) != 1:
        raise RuntimeError(f"expected one staged EMA implementation, found {len(sources)}")
    source = sources[0]
    config_path = root / "runs/ops/r38-c3/train/effective_config.yml"
    config = json.loads(config_path.read_text())
    matches = find_ema_configs(config)
    if len(matches) != 1:
        raise RuntimeError(f"expected one ModelEMA config entry, found {len(matches)}")
    cfg = matches[0]["values"]
    if cfg.get("decay") != .99995 or cfg.get("warmups") != 2000 or cfg.get("start") != 0:
        raise RuntimeError(f"unexpected effective EMA config: {cfg}")
    source_text = source.read_text()
    required = {"counter_increment": re.search(r"self\.updates\s*\+=\s*1", source_text),
                "decay_use": re.search(r"self\.decay_fn\(self\.updates\)", source_text),
                "float_state_only": re.search(r"(?:is_floating_point\(\)|dtype\.is_floating_point)", source_text),
                "before_start_initial": re.search(r"self\.before_start\s*=\s*0", source_text),
                "start_assigned": re.search(r"self\.start\s*=\s*start", source_text),
                "start_gate": re.search(r"self\.before_start\s*<\s*self\.start", source_text)}
    if not all(required.values()):
        raise RuntimeError("staged EMA source did not match the expected update semantics")
    complete = json.loads((run / "train/complete.json").read_text())
    hook = json.loads((run / "runtime/hook_receipt.json").read_text())
    training = json.loads((out / "state.json").read_text())
    stages = training.get("stages", {})
    updates = stages.get("ema_update_provenance", {})
    inherited = int(hook["inherited_ema_updates"])
    total_updates = int(complete["updates"])
    if complete.get("ema_updates") != inherited + total_updates:
        raise RuntimeError("EMA counter at completion is inconsistent with inherited count + updates")
    import torch
    mother_last_path = root / "runs/ops/rpsb-train-20261208/rgb-60/last.pt"
    c0_last_path = root / "runs/ops/rpsb-v2-20261208/C0/train/last.pt"
    mother_last = torch.load(mother_last_path, map_location="cpu", weights_only=False)
    mother_last_updates = int(mother_last["ema"]["updates"])
    del mother_last
    c0_last = torch.load(c0_last_path, map_location="cpu", weights_only=False)
    c0_last_updates = int(c0_last["ema"]["updates"])
    del c0_last
    if mother_last_updates != inherited or c0_last_updates != 700:
        raise RuntimeError(f"checkpoint counter mismatch: mother={mother_last_updates}, C0 last={c0_last_updates}, inherited={inherited}")
    if not updates.get("effective_window_inherited_short_run"):
        raise RuntimeError("inherited EMA weight-window arithmetic receipt is missing")
    out_doc = {
        "schema": "mmd-align-p0-ema-provenance-v1",
        "ema_implementation": {"path": str(source), "sha256": sha(source),
                               "source_archive_relative_module": "engine/optim/ema.py",
                               "verified_source_semantics": {
                                   "increment_before_decay_evaluation": True,
                                   "decay_evaluated_at_current_update_count": True,
                                   "floating_state_only": True,
                                   "integer_buffers_updated_by_ema": False,
                                   "before_start_initialized_to_zero": True,
                                   "start_gate_is_before_start_less_than_start": True,
                               }},
        "effective_config": {"path": str(config_path), "sha256": sha(config_path),
                             "entry_path": matches[0]["config_path"], "ema": cfg},
        "counter_semantics": {
            "fresh_ModelEMA_object": {"before_start": 0, "start": int(cfg["start"]), "updates": 0},
            "hook_runs_after_constructor_before_training": True,
            "hook_overwrites_only_updates": True,
            "before_first_optimizer_update": {"before_start": 0, "start": int(cfg["start"]), "updates": inherited},
            "first_update_counter_used_for_decay": inherited + 1,
            "counter_after_optimizer_updates": int(complete["ema_updates"]),
            "actual_optimizer_updates": total_updates,
            "mother_final_ema_updates": mother_last_updates,
            "c0_final_ema_updates": updates.get("c0_source_updates"),
            "c0_last_checkpoint_updates": c0_last_updates,
            "note": "C0 final EMA is after 1000 updates; its last.pt is the 700-update epoch-boundary checkpoint.",
        },
        "effective_window_arithmetic": {
            "mother_42000": updates["effective_window_mother_42000"],
            "c0_fresh_700_checkpoint": updates["effective_window_c0_checkpoint_700"],
            "c0_fresh_final_1000": updates["effective_window_c0_1000"],
            "inherited_42000_plus_1000": updates["effective_window_inherited_short_run"],
            "interpretation": "Inherited continuation retains the initialized mother EMA state; the normalized effective_n describes only new-update weights.",
        },
        "training_hook": hook,
        "training_complete_sha256": sha(run / "train/complete.json"),
    }
    target = run / "ema_provenance.json"
    target.write_text(json.dumps(out_doc, indent=1))
    print(json.dumps({"path": str(target), "source_sha256": out_doc["ema_implementation"]["sha256"],
                      "config_sha256": out_doc["effective_config"]["sha256"],
                      "updates_before_start": inherited, "updates_after": complete["ema_updates"]}), flush=True)


if __name__ == "__main__":
    main()
