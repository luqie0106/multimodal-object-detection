"""Incrementally sync MMD code to Windows and training results back to the Mac."""

import argparse
import base64
import gzip
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import subprocess
import sys
from tempfile import NamedTemporaryFile
from uuid import uuid4


ROOT = Path(__file__).resolve().parent
WINDOWS_ROOT = "C:/Users/96451/projects/mmd"
HOST = "tianxuan"
SSH_OPTIONS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=10"]
REMOTE_TIMEOUT = 45
MAX_WINDOWS_COMMAND = 7500  # Leave room below cmd.exe's 8191-character command-line limit.
REMOTE_BATCH_FIELDS = {"inspect": "paths", "prepare": "paths", "publish": "entries"}

PUSH_FILES = ("train_yolo_3modal.py", "test_yolo.py", "multimodal_config.py", "pyproject.toml", "README.md")
PACKAGE_SUFFIXES = {".py", ".yaml", ".yml", ".typed", ".html"}
SKIP_DIRS = {
    "__pycache__", "__pypackages__", "assets", "build", "cache", "conda-env", "conda_env",
    "dist", "env", "node_modules", "runs", "tmp", "venv", "wandb", "weights",
}
PULL_SKIP_DIRS = SKIP_DIRS | {"data", "datasets", "labels"}
RESULT_FILES = ("results.csv", "args.yaml", "hparams.yaml", "train.txt", "stdout.txt", "stderr.txt")
RESULT_SUFFIXES = (".log", ".png", ".jpg", ".jpeg", ".svg", ".pdf", ".webp")
WEIGHT_FILES = ("best.pt", "last.pt")
RESULT_ROOT = PurePosixPath("runs/rgbdt")

REMOTE_SCRIPT = r"""
param($request)
$ErrorActionPreference = 'Stop'
$reparse = [IO.FileAttributes]::ReparsePoint
$root = $request.root.Replace('/', '\')

function Get-SafeItem($path, $directory) {
    try { $item = Get-Item -LiteralPath $path -Force }
    catch [System.Management.Automation.ItemNotFoundException] { return }
    if (($item.Attributes -band $reparse) -or ($item.PSIsContainer -ne $directory)) {
        throw "Unexpected file type or reparse point: $path"
    }
    return $item
}

function Find-Item($base, $relative, $directory, $create = $false) {
    $parts = $relative.Split('/')
    for ($i = 0; $i -lt $parts.Count; $i++) {
        $base = Join-Path $base $parts[$i]
        $isDir = $directory -or ($i -lt $parts.Count - 1)
        $item = Get-SafeItem $base $isDir
        if ($null -eq $item) {
            if (!$create -or !$isDir) { return }
            $item = [IO.Directory]::CreateDirectory($base)
        }
    }
    return $item
}

function Get-Record($relative, $file) {
    @{
        path = $relative
        size = $file.Length
        mtime = ([DateTimeOffset]$file.LastWriteTimeUtc).ToUnixTimeSeconds()
    }
}

function Get-Results($directory, $relative) {
    foreach ($item in Get-ChildItem -LiteralPath $directory -Force) {
        if ($item.Name.StartsWith('.') -or ($item.Attributes -band $reparse)) { continue }
        $child = "$relative/$($item.Name)"
        if ($item.PSIsContainer) {
            if ($item.Name -notin $request.skip -and !$item.Name.EndsWith('.egg-info', 'OrdinalIgnoreCase')) {
                Get-Results $item.FullName $child
            } elseif ($request.weights -and $item.Name -eq 'weights' -and $relative.Split('/').Count -eq 3) {
                foreach ($name in $request.weightFiles) {
                    $weight = Get-SafeItem (Join-Path $item.FullName $name) $false
                    if ($null -ne $weight) { Get-Record "$child/$name" $weight }
                }
            }
        } elseif ($item.Name -in $request.resultFiles -or $item.Extension -in $request.resultSuffixes) {
            Get-Record $child $item
        }
    }
}

$drive = [IO.Path]::GetPathRoot($root)
if ($null -eq (Find-Item $drive $root.Substring($drive.Length).Replace('\', '/') $true)) {
    throw "Windows project root is missing: $root"
}
switch ($request.operation) {
    'inspect' {
        $records = @(foreach ($path in $request.paths) {
            $file = Find-Item $root $path $false
            if ($null -ne $file) { Get-Record $path $file }
        })
        ConvertTo-Json -InputObject $records -Compress
    }
    'results' {
        $dir = Find-Item $root $request.resultRoot $true
        $records = @(if ($null -ne $dir) { Get-Results $dir.FullName $request.resultRoot })
        ConvertTo-Json -InputObject $records -Compress
    }
    'prepare' {
        foreach ($path in $request.paths) {
            $null = Find-Item $root $path $false $true
        }
    }
    'publish' {
        foreach ($entry in $request.entries) {
            $staged = Find-Item $root $entry.staged $false
            if ($null -eq $staged -or $staged.Length -ne $entry.size) {
                throw "Incomplete upload: $($entry.path)"
            }
            $target = Find-Item $root $entry.path $false
            $destination = Join-Path $root $entry.path.Replace('/', '\')
            $stamp = [DateTimeOffset]::FromUnixTimeSeconds($entry.mtime).UtcDateTime
            [IO.File]::SetLastWriteTimeUtc($staged.FullName, $stamp)
            if ($entry.createOnly -and $null -ne $target) {
                throw "Target created during upload: $($entry.path)"
            }
            if ($null -eq $target) {
                [IO.File]::Move($staged.FullName, $destination)
            } else {
                [IO.File]::Replace($staged.FullName, $destination, [NullString]::Value)
            }
        }
    }
}
"""


def run_command(command, payload, *, timeout=None):
    result = subprocess.run(
        command, input=payload, capture_output=True, encoding="utf-8", errors="replace", timeout=timeout,
    )
    if result.returncode:
        detail = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f"{command[0]} failed ({result.returncode}): {detail}")
    return result.stdout


def powershell_requests(operation, options):
    # Keep the request in the command so Windows SSH never has to deliver stdin to PowerShell.
    request = dict(operation=operation, root=WINDOWS_ROOT, **options)
    message = json.dumps(dict(script=REMOTE_SCRIPT, request=request), separators=(",", ":")).encode("utf-8")
    packed = base64.b64encode(gzip.compress(message, mtime=0)).decode("ascii")
    bootstrap = r"""
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
$ProgressPreference = 'SilentlyContinue'
$ErrorActionPreference = 'Stop'
try {
    $bytes = [Convert]::FromBase64String($env:MMD_SYNC_REQUEST)
    $stream = [IO.Compression.GZipStream]::new([IO.MemoryStream]::new($bytes), [IO.Compression.CompressionMode]::Decompress)
    $reader = [IO.StreamReader]::new($stream, [Text.Encoding]::UTF8)
    $message = ConvertFrom-Json -InputObject ($reader.ReadToEnd())
    $reader.Dispose()
    & ([ScriptBlock]::Create($message.script)) $message.request
} catch {
    [Console]::Error.WriteLine($_.Exception.Message)
    exit 1
}
"""
    encoded = base64.b64encode(bootstrap.encode("utf-16le")).decode("ascii")
    # Only Base64 data enters the shell command. The variable belongs to this cmd.exe process.
    command = (
        f'cmd.exe /d /s /c "set MMD_SYNC_REQUEST={packed}&&'
        f'powershell.exe -NoProfile -NonInteractive -EncodedCommand {encoded}"'
    )
    if len(command) <= MAX_WINDOWS_COMMAND:
        yield command
        return

    field = REMOTE_BATCH_FIELDS.get(operation)
    items = options.get(field, ())
    if len(items) < 2:
        raise ValueError(f"Windows PowerShell {operation!r} request exceeds the command-line limit")
    middle = len(items) // 2
    yield from powershell_requests(operation, {**options, field: items[:middle]})
    yield from powershell_requests(operation, {**options, field: items[middle:]})


def remote(operation, **options):
    requests = list(powershell_requests(operation, options))
    outputs = []
    for index, command in enumerate(requests, start=1):
        stage = f"Windows PowerShell {operation!r} on {HOST}"
        if len(requests) > 1:
            stage += f" (batch {index}/{len(requests)})"
            print(stage, file=sys.stderr, flush=True)
        try:
            outputs.append(run_command(["ssh", "-n", "-T", *SSH_OPTIONS, HOST, command], None, timeout=REMOTE_TIMEOUT))
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"{stage} timed out after {REMOTE_TIMEOUT}s") from None
    if operation == "inspect" and len(outputs) > 1:
        return json.dumps([entry for batch in outputs for entry in json.loads(batch)])
    return "".join(outputs)


def windows_path(relative):
    return f"/{WINDOWS_ROOT}/{relative}"


def sftp_quote(path):
    # Quoting handles spaces. Escape SFTP's own globs as well as quote/backslash syntax.
    path = str(path)
    if re.search(r"[\x00-\x1f\x7f]", path):
        raise ValueError(f"Unsupported SFTP path: {path!r}")
    return '"' + re.sub(r'([\\\"*?\[\]])', r'\\\1', path) + '"'


def transfer(commands):
    run_command(["sftp", *SSH_OPTIONS, "-b", "-", HOST], "\n".join(commands) + "\n")


def validate_relative(name):
    path = PurePosixPath(name)
    if path.is_absolute() or not path.parts or path.as_posix() != name:
        raise ValueError(f"Invalid relative path: {name!r}")
    for part in path.parts:
        if (
            part in {".", ".."} or part.endswith((".", " "))
            or re.search(r'[<>:"\\|?*\[\]\x00-\x1f\x7f]', part)
            or re.fullmatch(r"CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³]", part.split(".")[0], re.I)
        ):
            raise ValueError(f"Unsupported Windows path: {name!r}")
    return path


def skip_directory(name):
    return name.startswith(".") or name.lower() in SKIP_DIRS or name.endswith(".egg-info")


def package_files(directory):
    for path in directory.iterdir():
        name = path.name.lower()
        relative = path.relative_to(ROOT).as_posix()
        if not path.is_symlink() and path.is_dir():
            if skip_directory(name) or relative == "ultralytics/cfg/datasets/splits":
                continue
            if name in {"data", "datasets"} and relative not in {"ultralytics/data", "ultralytics/cfg/datasets"}:
                continue
            yield from package_files(path)
        elif (
            path.suffix.lower() in PACKAGE_SUFFIXES and not name.startswith((".", "credentials.", "secrets."))
            and name not in {"local_settings.py", "args.yaml"}
        ):
            yield relative


def local_file(relative, create_parents=False):
    """Return an in-root path and its attributes without following symbolic links."""
    parts = validate_relative(relative).parts
    path = ROOT
    for part in parts[:-1]:
        path /= part
        try:
            mode = path.lstat().st_mode
        except FileNotFoundError:
            if not create_parents:
                return ROOT / relative, None
            path.mkdir()
            mode = path.lstat().st_mode
        if not stat.S_ISDIR(mode):
            raise ValueError(f"Expected a real directory: {path}")
    path /= parts[-1]
    try:
        attrs = path.lstat()
    except FileNotFoundError:
        return path, None
    if not stat.S_ISREG(attrs.st_mode):
        raise ValueError(f"Expected a regular file: {path}")
    return path, attrs


def attributes(info):
    return (info.st_size, info.st_mtime_ns // 1_000_000_000) if info is not None else None


def remote_files(operation, **options):
    files = {}
    seen = set()
    for entry in json.loads(remote(operation, **options)):
        name = entry["path"]
        validate_relative(name)
        if name.casefold() in seen:
            raise ValueError(f"Conflicting Windows filename: {name}")
        seen.add(name.casefold())
        files[name] = (entry["size"], entry["mtime"])
    return files


def push_files():
    if not stat.S_ISDIR((ROOT / "ultralytics").lstat().st_mode):
        raise ValueError("Expected a real ultralytics directory")
    files = {}
    seen = set()
    for name in sorted((*PUSH_FILES, *package_files(ROOT / "ultralytics"))):
        if name.casefold() in seen:
            raise ValueError(f"Conflicting Windows filename: {name}")
        seen.add(name.casefold())
        path, info = local_file(name)
        if info is None:
            raise FileNotFoundError(path)
        files[name] = attributes(info)
    return files


def pull_files(weights):
    files = remote_files(
        "results", resultRoot=str(RESULT_ROOT), skip=sorted(PULL_SKIP_DIRS), weights=weights,
        resultFiles=RESULT_FILES, resultSuffixes=RESULT_SUFFIXES, weightFiles=WEIGHT_FILES,
    )
    for name in files:
        path = PurePosixPath(name)
        parts = path.relative_to(RESULT_ROOT).parts
        if (
            any(part.lower() in PULL_SKIP_DIRS or skip_directory(part) for part in parts[:-1])
            or path.name.startswith(".")
        ):
            if (
                weights and len(parts) == 3 and not skip_directory(parts[0])
                and parts[1].lower() == "weights" and path.name.lower() in WEIGHT_FILES
            ):
                continue
            raise ValueError(f"Unexpected training output: {name}")
        if path.name.lower() not in RESULT_FILES and path.suffix.lower() not in RESULT_SUFFIXES:
            raise ValueError(f"Unexpected training output: {name}")
    return files


def upload(changes, *, missing_only=False):
    entries = [
        dict(path=name, staged=str(PurePosixPath(name).with_name(f"mmd-sync-{uuid4().hex}.tmp")),
             size=size, mtime=mtime, createOnly=missing_only)
        for name, (size, mtime) in changes.items()
    ]
    remote("prepare", paths=[entry["path"] for entry in entries])
    print(f"Uploading {len(entries)} staged files via SFTP...", file=sys.stderr, flush=True)
    transfer([
        f"put {sftp_quote(ROOT / entry['path'])} {sftp_quote(windows_path(entry['staged']))}"
        for entry in entries
    ])
    for name, initial in changes.items():
        if attributes(local_file(name)[1]) != initial:
            raise RuntimeError(f"Local source changed during upload: {name}")
    remote("publish", entries=entries)


def download(changes, *, missing_only=False):
    staging = {}
    try:
        for name in changes:
            path, _ = local_file(name, create_parents=True)
            with NamedTemporaryFile(prefix=".mmd-sync-", suffix=".tmp", dir=path.parent, delete=False) as temp:
                staging[name] = Path(temp.name)
        transfer([
            f"get {sftp_quote(windows_path(name))} {sftp_quote(temp)}" for name, temp in staging.items()
        ])
        latest = remote_files("inspect", paths=list(changes))
        for name, temp in staging.items():
            size, mtime = changes[name]
            if temp.stat().st_size != size or latest.get(name) != (size, mtime):
                raise RuntimeError(f"Remote output changed during download: {name}")
        for name, temp in staging.items():
            path, _ = local_file(name)
            timestamp = changes[name][1]
            os.utime(temp, (timestamp, timestamp))
            if missing_only:
                os.link(temp, path)
            else:
                os.replace(temp, path)
    finally:
        for temp in staging.values():
            temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("direction", choices=("push", "pull"))
    parser.add_argument("--dry-run", action="store_true", help="show planned transfers without writing files")
    parser.add_argument("--weights", action="store_true", help="pull best.pt and last.pt after training has stopped")
    parser.add_argument("--file", action="append", metavar="PATH",
                        help="transfer only this project-relative file (repeatable)")
    parser.add_argument("--missing-only", action="store_true",
                        help="with --file, preserve existing same-size files and reject size conflicts")
    args = parser.parse_args()
    if args.weights and args.direction != "pull":
        parser.error("--weights is only available for pull")
    if args.weights and args.file:
        parser.error("--weights cannot be combined with --file")
    if args.missing_only and not args.file:
        parser.error("--missing-only requires --file")

    try:
        if args.file:
            for name in args.file:
                validate_relative(name)
            if len({name.casefold() for name in args.file}) != len(args.file):
                raise ValueError("Duplicate --file paths")
        if args.direction == "push":
            source = ({name: attributes(local_file(name)[1]) for name in args.file}
                      if args.file else push_files())
            if missing := [name for name, info in source.items() if info is None]:
                raise FileNotFoundError(f"Local source missing: {', '.join(missing)}")
            print(f"Inspecting {len(source)} Windows paths on {HOST}...", file=sys.stderr, flush=True)
            target = remote_files("inspect", paths=list(source))
            sync = upload
        else:
            source = remote_files("inspect", paths=args.file) if args.file else pull_files(args.weights)
            if args.file and (missing := [name for name in args.file if name not in source]):
                raise FileNotFoundError(f"Windows source missing: {', '.join(missing)}")
            target = {name: attributes(local_file(name)[1]) for name in source}
            sync = download

        if args.missing_only:
            for name, info in source.items():
                existing = target.get(name)
                if existing is not None and existing[0] != info[0]:
                    raise ValueError(f"Existing destination has a different size: {name}")
                if existing is not None:
                    target[name] = info
        changes = {name: info for name, info in sorted(source.items()) if info != target.get(name)}
        added = sum(target.get(name) is None for name in changes)
        updated = len(changes) - added
        skipped = len(source) - len(changes)
        size = sum(info[0] for info in changes.values())
        for name in changes:
            action = "ADD" if target.get(name) is None else "UPDATE"
            print(f"{action:6} {name}")
        skipped_label = "existing with matching size" if args.missing_only else "unchanged"
        print(f"Planned: {added} new, {updated} updated, {skipped} {skipped_label}, {size:,} bytes", flush=True)
        if changes and not args.dry_run:
            sync(changes, missing_only=args.missing_only)
        print(f"Transferred: {0 if args.dry_run else size:,} bytes")
    except KeyboardInterrupt:
        parser.exit(130, "Sync interrupted.\n")
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Sync failed: {error}\n")


if __name__ == "__main__":
    main()
