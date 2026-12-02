"""Read-only 300-second Mac observer of the single existing Windows R28 job."""
import argparse
import base64
import datetime as dt
import json
from pathlib import Path
import subprocess
import time

PS = r'''
$ErrorActionPreference='Stop'
Set-Location C:/Users/96451/projects/mmd
$n='mmd-r28-x-1024-cpu3'; $job="runs/ops/r28-jobs/$n"; $p="$job/managed"; $r="runs/rgbdt/$n"
$attempt=(Get-Content "$p/current_attempt.txt" -Raw).Trim(); $a=Split-Path $attempt -Leaf
$e=Get-Content "$r/epochs.jsonl" -Tail 1 | ConvertFrom-Json
$s=Get-Content "$job/managed-state/state.json" -Raw | ConvertFrom-Json
$stages=@('train','final-collect','final-native_score','final-score','best-collect','best-native_score','best-score')
$done=@($stages | Where-Object { Test-Path "$p/$_/completed.json" }); $stage=$stages | Where-Object { $_ -notin $done } | Select-Object -First 1
$log=''; if ($stage -and (Test-Path "$p/$stage")) {$dir=Get-ChildItem "$p/$stage" -Directory | Sort-Object Name -Descending | Select-Object -First 1; if ($dir -and (Test-Path "$($dir.FullName)/stdout.log")) {$log=Get-Content "$($dir.FullName)/stdout.log" -Tail 1}}
$exitcode=$null; if(Test-Path "$attempt/exit_code.txt") {$exitcode=[int]((Get-Content "$attempt/exit_code.txt" -Raw).Trim())}
[ordered]@{utc=[datetime]::UtcNow.ToString('o');attempt=$a;epoch=$e.epoch;best=$e.best;native=$e.native.coco_eval_bbox[0];batch=$s.batch;oom=($s.b1_ooms+$s.b2_ooms);stalled=$s.stalled_recoveries;stage=$stage;completed=$done;tail="$log";gpu=(nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader,nounits);marker=(Test-Path "$p/complete.json");exit_code=$exitcode} | ConvertTo-Json -Compress -Depth 4
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=Path)
    a = parser.parse_args()
    a.log.parent.mkdir(parents=True, exist_ok=True)
    if a.log.exists() and a.log.stat().st_size:
        previous = json.loads(a.log.read_text().splitlines()[-1])
        if previous.get('exit_code') is None:
            stamp = dt.datetime.fromisoformat(previous['utc'][:19] + '+00:00').timestamp()
            time.sleep(max(0, min(300, stamp + 300 - time.time())))
    argv = ['ssh', '-n', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=20', 'tianxuan',
            'powershell.exe -NoProfile -NonInteractive -EncodedCommand ' + base64.b64encode(PS.encode('utf-16le')).decode()]
    while True:
        start = time.monotonic()
        try:
            proc = subprocess.run(argv, capture_output=True, timeout=60)
            if proc.returncode:
                raise RuntimeError(f'ssh exit {proc.returncode}: {proc.stderr.decode(errors="replace")[-650:]}')
            row = json.loads(proc.stdout.decode('utf-8-sig'))
        except (ValueError, OSError, subprocess.TimeoutExpired, RuntimeError) as exc:
            row = {'utc': dt.datetime.now(dt.timezone.utc).isoformat(), 'observation_error': str(exc)}
        with a.log.open('a', encoding='utf8') as f:
            print(json.dumps(row, ensure_ascii=False), file=f, flush=True)
        if row.get('exit_code') is not None:
            if not row['exit_code'] and not row['marker']:
                raise RuntimeError('Launcher exit 0 without completion marker')
            return row['exit_code']
        time.sleep(max(0, 300 - (time.monotonic() - start)))


if __name__ == '__main__':
    raise SystemExit(main())
