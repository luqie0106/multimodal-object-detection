"""Install the user systemd R45 job, or request its checkpoint-boundary stop."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]


def install(a):
    run = a.run_dir.resolve()
    assert a.admission_dir is not None, "An explicit accepted Linux admission is required"
    admission = a.admission_dir.resolve()
    accepted = json.loads((admission / "accepted.json").read_bytes())
    assert accepted["passed"] and accepted["checkpoint_read_paths_verified"]
    assert accepted["optimizer_steps"] == [1615, 1616]
    assert (run / "formal/request.json").is_file()
    assert (ROOT / ".r45-envs/ltdetr/bin/python").is_file()
    unit_dir = Path.home() / ".config/systemd/user"
    unit_dir.mkdir(parents=True, exist_ok=True)
    (run / "logs").mkdir(exist_ok=True)
    service = f"""[Unit]
Description=R45 Linux admitted resume and automatic export/scoring
After=default.target

[Service]
Type=exec
WorkingDirectory={ROOT}
ExecStart=/bin/bash {ROOT}/research/r45/run_linux.sh {run} {ROOT}/datasets/Train2000 large resume
ExecStop={ROOT}/.r45-envs/ltdetr/bin/python -B {ROOT}/research/r45/linux_service.py stop --run-dir {run} --pid $MAINPID
StandardOutput=append:{run}/logs/systemd.stdout.log
StandardError=append:{run}/logs/systemd.stderr.log
Environment=PYTHONUNBUFFERED=1
Environment=R45_LINUX_ADMISSION={admission}
CPUAccounting=yes
CPUWeight=80
MemoryAccounting=yes
MemoryHigh=10G
MemoryMax=12G
MemorySwapMax=2G
TasksMax=512
OOMPolicy=stop
KillMode=control-group
TimeoutStopSec=900
SuccessExitStatus=75
Restart=no

[Install]
WantedBy=default.target
"""
    path = unit_dir / "mmd-r45.service"
    if path.exists() and path.read_text() != service:
        raise RuntimeError(f"Existing service differs: {path}")
    path.write_text(service)
    subprocess.run(["systemctl", "--user", "daemon-reload"], check=True)
    subprocess.run(["systemd-analyze", "--user", "verify", str(path)], check=True)
    print(json.dumps({"installed": str(path), "run_dir": str(run), "started": False,
                      "cpu": "weighted dynamic scheduling over all online CPUs; no affinity/quota",
                      "memory_high_gib": 10, "memory_max_gib": 12, "swap_max_gib": 2}))


def stop(a):
    if not a.pid or not Path(f"/proc/{a.pid}").exists():
        return
    marker = a.run_dir / "formal/PAUSE_REQUESTED"
    temp = marker.with_suffix(".tmp")
    temp.write_text(json.dumps({"requested": True, "reason": "systemd-stop"}))
    temp.replace(marker)
    until = time.monotonic() + 840
    while Path(f"/proc/{a.pid}").exists() and time.monotonic() < until:
        time.sleep(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("install", "stop"))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--admission-dir", type=Path)
    parser.add_argument("--pid", type=int, default=0)
    args = parser.parse_args()
    globals()[args.mode](args)
