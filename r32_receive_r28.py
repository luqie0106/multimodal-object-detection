"""Mac: wait for one archive attempt, verify transport+entries, publish small evidence."""
import argparse
import base64
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile
from zipfile import ZipFile


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('attempt', choices=[f'{v:02d}' for v in range(1, 10)])
    a = p.parse_args()
    root = 'C:/Users/96451/projects/mmd/runs/ops/r32-archive/mmd-r28-x-1024-cpu3'
    ps = r'''$ErrorActionPreference='Stop'; $d='ATTEMPT'; $f="$d/exit_code.txt";
$watch=[IO.FileSystemWatcher]::new($d,'exit_code.txt');$watch.EnableRaisingEvents=$true;
try{while(!(Test-Path $f)){[void]$watch.WaitForChanged([IO.WatcherChangeTypes]::All,60000)}}finally{$watch.Dispose()}
$code=[int](Get-Content $f -Raw).Trim(); if($code -ne 0){Write-Output "archive exit $code; see $d"; exit $code}; Get-Content "$d/stdout.log" -Tail 1'''.replace('ATTEMPT', f'{root}/attempt-{a.attempt}')
    opts = ['-o', 'ConnectTimeout=25', '-o', 'ServerAliveInterval=30', '-o', 'ServerAliveCountMax=6']
    cmd = 'powershell.exe -NoProfile -NonInteractive -EncodedCommand ' + base64.b64encode(ps.encode('utf-16le')).decode()
    record = json.loads(subprocess.check_output(['ssh', '-n', *opts, 'tianxuan', cmd], text=True).strip())
    dest = Path('docs/evidence/r32_astra/r28')
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temp:
        archive = Path(temp) / 'evidence.zip'
        subprocess.run(['scp', '-q', *opts, 'tianxuan:' + root + '/evidence.zip', str(archive)], check=True)
        if archive.stat().st_size != record['bytes'] or sha256(archive.read_bytes()).hexdigest() != record['sha256']:
            raise ValueError('Evidence transfer differs from Windows SHA or bytes')
        with ZipFile(archive) as z:
            if z.testzip() is not None:
                raise ValueError('Bad CRC')
            names = z.namelist()
            expected = {n: h for h, n in (s.split('  ', 1) for s in z.read('SHA256SUMS.txt').decode().splitlines())}
            if len(names) != len(expected) + 1 or set(names) != expected.keys() | {'SHA256SUMS.txt'}:
                raise ValueError('Unexpected or duplicate archive member')
            for n, h in expected.items():
                if not (dest / n).resolve().is_relative_to(dest.resolve()) or sha256(z.read(n)).hexdigest() != h:
                    raise ValueError('Bad entry ' + n)
            for n in names:
                raw = z.read(n)
                path = dest / n
                if path.exists() and path.read_bytes() != raw:
                    raise FileExistsError(path)
                if not path.is_file():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(raw)
    print(json.dumps(record, indent=2))
    (dest / 'transport.json').write_text(json.dumps({**record, 'attempt': a.attempt, 'exit_code': 0,
        'mac_sha256_and_crc_verified': True, 'entries': len(names)}, indent=2) + '\n')


if __name__ == '__main__':
    main()
