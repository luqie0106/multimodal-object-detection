"""Temporarily point the existing TX Monitor pipeline collector at P0."""
import argparse
import hashlib
import json
import os
from pathlib import Path

CONFIG = Path.home() / ".config/tx-monitor/config.json"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def atomic(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".align-p0-tmp")
    temp.write_bytes(data)
    os.chmod(temp, 0o600)
    os.replace(temp, path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("activate", "restore"))
    p.add_argument("--unit", default="mmd-align-next-p0-20261208.service")
    p.add_argument("--status-file", type=Path, default=Path("runs/research/align_next_p0_20261208/status.json"))
    p.add_argument("--receipt", type=Path, required=True)
    p.add_argument("--backup", type=Path, required=True)
    a = p.parse_args()
    if not CONFIG.is_file():
        raise SystemExit("existing TX Monitor config not found; refusing to create a new one")
    if a.action == "activate":
        original = CONFIG.read_bytes()
        if a.backup.exists():
            raise SystemExit("monitor backup already exists; inspect previous P0 attempt")
        config = json.loads(original)
        if config.get("status_file") == str(a.status_file.resolve()) and config.get("unit") == a.unit:
            raise SystemExit("TX Monitor is already configured for this P0 unit")
        a.backup.parent.mkdir(parents=True, exist_ok=True)
        a.backup.write_bytes(original)
        os.chmod(a.backup, 0o600)
        config["unit"] = a.unit
        config["status_file"] = str(a.status_file.resolve())
        configured = (json.dumps(config, indent=2) + "\n").encode()
        atomic(CONFIG, configured)
        a.receipt.parent.mkdir(parents=True, exist_ok=True)
        a.receipt.write_text(json.dumps({"config_path": str(CONFIG), "backup_path": str(a.backup),
                                        "original_sha256": sha(original), "active_sha256": sha(configured),
                                        "unit": a.unit, "status_file": str(a.status_file.resolve())}, indent=2))
        print(json.dumps({"action": "activated", "unit": a.unit, "status_file": str(a.status_file.resolve()),
                          "original_sha256": sha(original), "active_sha256": sha(configured)}), flush=True)
    else:
        if not a.backup.is_file() or not a.receipt.is_file():
            raise SystemExit("monitor backup/receipt missing; refusing to alter current config")
        receipt = json.loads(a.receipt.read_text())
        current = CONFIG.read_bytes()
        if sha(current) != receipt["active_sha256"]:
            raise SystemExit("TX Monitor config changed during P0; refusing to overwrite an external update")
        backup = a.backup.read_bytes()
        if sha(backup) != receipt["original_sha256"]:
            raise SystemExit("saved TX Monitor config backup hash mismatch")
        atomic(CONFIG, backup)
        print(json.dumps({"action": "restored", "original_sha256": sha(backup)}), flush=True)


if __name__ == "__main__":
    main()
