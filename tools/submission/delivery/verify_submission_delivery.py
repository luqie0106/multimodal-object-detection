#!/usr/bin/env python3
"""Read-only final delivery gate for MMD contest results.zip. No models or writes."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import datetime
import hashlib
import hmac
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import stat
import uuid
import zlib
import sys
import unicodedata
import zipfile

OFFICIAL_IDENTITY_SHA256 = "247dc78ba0ae15b9653ab25dec60cef3ef8b2efdd58acbc272852609dd971931"
OFFICIAL_STEMS_SHA256 = "5d94b34ac95a22bad67077da2385cb897e07b0a9febb766104be4ea3a2123e70"
DEFAULT_IDENTITY = Path(__file__).with_name("official_test1000_stems.json")
IMAGES = 1000
CLASSES = 12
MAX_BOXES = 100
MAX_TXT_BYTES = 16384
MAX_ZIP_BYTES = 32 << 20
MAX_IDENTITY_BYTES = 4 << 20
ID_PATTERN = re.compile(r"[A-Za-z]*[0-9][A-Za-z0-9]*\Z")
SHA_PATTERN = re.compile(r"[a-fA-F0-9]{64}\Z")
CLASS_PATTERN = re.compile(r"(?:[0-9]|1[01])\Z")
DECIMAL8 = re.compile(rb"-?(?:0|1)\.[0-9]{8}\Z")


class VerificationError(ValueError):
    pass


def require(ok, reason):
    if not ok:
        raise VerificationError(reason)


def hex_digest(value, label):
    require(isinstance(value, str) and SHA_PATTERN.fullmatch(value), f"{label}: 连续 64 位十六进制 SHA256 才有效")
    return value.lower()


def directory_parts(name):
    """Parse the first ASCII hyphen after ID and the last before date. Scheme may contain hyphens."""
    parts = name.split("-")
    require(len(parts) >= 3, "交付目录必须使用 实验编号-方案-YYYYMMDD")
    experiment, scheme, date = parts[0], "-".join(parts[1:-1]), parts[-1]
    require(ID_PATTERN.fullmatch(experiment), "实验编号须含数字，可带英文字母，例如 229 或 R44")
    normalized = unicodedata.normalize("NFC", scheme)
    require(0 < len(normalized) <= 100 and normalized[0].isalnum() and normalized[-1].isalnum() and
            all(c.isalnum() or c in "-_.+" for c in normalized) and
            not scheme.startswith(".") and ".." not in scheme,
            "方案须为安全的目录别名：字母、数字、中文及 -_.+，首尾为字母或数字")
    require(re.fullmatch(r"[0-9]{8}", date), "日期须为 YYYYMMDD")
    try:
        value = datetime.datetime.strptime(date, "%Y%m%d").date()
    except ValueError as e:
        raise VerificationError("交付目录日期不是有效的公历日期") from e
    return experiment, scheme, value


def verify_delivery_path(archive, expected_directory=None):
    """Final artifact only. Temporary pending.zip intentionally uses the historical content checker."""
    p = Path(archive)
    require(p.name == "results.zip", "最终 ZIP basename 必须逐字符等于 results.zip（区分大小写）")
    require(not p.parent.is_symlink(), "交付目录不能是符号链接")
    experiment, scheme, date = directory_parts(p.parent.name)
    if expected_directory is not None:
        require(Path(expected_directory).name == expected_directory, "预期目录仅填目录名，不填路径")
        directory_parts(expected_directory)
        require(unicodedata.normalize("NFC", p.parent.name) == unicodedata.normalize("NFC", expected_directory),
                "交付目录与已核验的预定目标不一致")
    return {"experiment": experiment, "scheme": scheme, "date": date.isoformat(), "directory": p.parent.name}


def digest_read(handle):
    h = hashlib.sha256()
    for block in iter(lambda: handle.read(1 << 20), b""):
        h.update(block)
    return h.hexdigest()


def fingerprint(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


@contextmanager
def stable_file(path, max_size):
    """Hash and inspect the same descriptor; refuse links and replacement during validation."""
    if not hasattr(os, "O_NOFOLLOW"):
        raise VerificationError("请在支持不跟随符号链接的 Mac 或 Linux 上验包")
    p = Path(path)
    try:
        fd = os.open(p, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError as e:
        raise VerificationError(f"无法只读打开真实文件 {p}: {e}") from e
    with os.fdopen(fd, "rb") as f:
        before = os.fstat(f.fileno())
        require(stat.S_ISREG(before.st_mode), f"{p.name}: 必须是普通文件")
        require(0 < before.st_size <= max_size, f"{p.name}: 超出验包文件大小范围")
        yield f, before
        try:
            end = p.lstat()
        except OSError as e:
            raise VerificationError(f"{p.name}: 验证期间路径已变") from e
        require(fingerprint(before) == fingerprint(os.fstat(f.fileno())) == fingerprint(end),
                f"{p.name}: 验证期间文件发生变化")


def official_members(path, expected_identity_sha=None):
    allowed = ({OFFICIAL_IDENTITY_SHA256, OFFICIAL_STEMS_SHA256} if expected_identity_sha is None else
               {hex_digest(expected_identity_sha, "官方 identity")})
    with stable_file(path, MAX_IDENTITY_BYTES) as (f, _):
        body = f.read()
        got = hashlib.sha256(body).hexdigest()
        require(any(hmac.compare_digest(got, h) for h in allowed), "Test1000 官方身份名单 SHA256 不符")
        try:
            obj = json.loads(body)
        except (ValueError, KeyError, TypeError) as e:
            raise VerificationError("Test1000 identity 不是有效的 JSON") from e
    require(isinstance(obj, dict), "Test1000 identity 缺失可验证字段")
    if obj.get("schema") == "mmd_official_test1000_stems_v1":
        stems = obj.get("stems")
        require(obj.get("count") == IMAGES and obj.get("source_identity_sha256") == OFFICIAL_IDENTITY_SHA256 and
                obj.get("source_directory") == "datasets/Test1000/visible" and isinstance(stems, list) and
                all(isinstance(t, str) for t in stems) and stems == sorted(stems),
                "紧凑官方 stem 名单的来源或结构不符")
    else:
        ids = obj.get("official_visible_ids")
        require(isinstance(ids, list), "Test1000 identity 缺失 official_visible_ids")
        stems = []
        for s in ids:
            require(isinstance(s, str) and s, "官方 ID 非法")
            p = PurePosixPath(s.replace(chr(92), "/"))
            require(p.stem and p.suffix.lower() in {".png", ".jpg", ".jpeg"}, "官方可见光 ID 后缀非法")
            stems.append(p.stem)
    require(len(stems) == IMAGES, "官方可见光 ID 必须恰好 1000 个")
    ret = set()
    for s in stems:
        require(s not in {"", ".", ".."} and "/" not in s and chr(92) not in s and all(ord(c) >= 32 for c in s), "官方 stem 非法")
        r = s + ".txt"
        require(r not in ret, "官方 ID 的 stem 重复")
        ret.add(r)
    return ret, got


def check_txt(name, body, strict_wire=False):
    require(b"\0" not in body, f"{name}: 含 NUL")
    if strict_wire:
        require(b"\r" not in body and (not body or body.endswith(b"\n")), f"{name}: 非标准 LF 文本")
    try:
        # Existing modern emitter uses ASCII; keep the accepted six-field contract.
        lines = body.decode("ascii").splitlines()
    except UnicodeDecodeError as e:
        raise VerificationError(f"{name}: 非 ASCII 预测文本") from e
    require(len(lines) <= MAX_BOXES, f"{name}: 每图最多 100 框")
    last = 1.0
    inversions, excursions, largest = 0, 0, 0.
    for number, line in enumerate(lines, 1):
        where = f"{name}:{number}"
        fields = line.split()
        require(len(fields) == 6 and CLASS_PATTERN.fullmatch(fields[0]), f"{where}: 需有六字段且类别 0–11")
        if strict_wire:
            b = line.encode("ascii").split(b" ")
            require(len(b) == 6 and all(DECIMAL8.fullmatch(x) for x in b[1:]),
                    f"{where}: 非官方写包器单空格、八位小数格式")
        try:
            x, y, w, h, score = map(float, fields[1:])
        except ValueError as e:
            raise VerificationError(f"{where}: 非法浮点字段") from e
        require(all(math.isfinite(v) and 0 <= v <= 1 for v in (x, y, w, h, score)) and w > 0 and h > 0,
                f"{where}: 非有限、越界或退化的六个线格式字段")
        inverted = score > last
        require(not strict_wire or not inverted, f"{where}: 置信度不是降序")
        inversions += inverted
        last = score
        leak = max(0.0, w/2-x, h/2-y, x+w/2-1, y+h/2-1)
        excursions += leak > 0.
        largest = max(leak, largest)
    return len(lines), inversions, excursions, largest


def inspect_bytes(f, names, expected, strict_wire=False):
    """Hash and inspect current descriptor; accepts private temp/source without a delivery basename."""
    rows, inversions, excursions, largest, empty = 0, 0, 0, 0.0, 0
    f.seek(0)
    got = digest_read(f)
    require(hmac.compare_digest(got, expected), "传输后 SHA256 与可信生产回执不一致")
    f.seek(0)
    try:
        with zipfile.ZipFile(f) as z:
            infos = z.infolist()
            a = [x.filename for x in infos]
            require(len(a) == len(set(a)) == IMAGES, "ZIP 须有恰好 1000 个不重复的 TXT")
            require(set(a) == names, "ZIP 的 1000 个名字与官方可见光 ID 不一致（也不允许嵌套/额外文件）")
            if strict_wire:
                require(not z.comment and a == sorted(names), "非官方写包器的无备注、排序成员布局")
            for x in infos:
                require(not x.is_dir() and not (x.flag_bits & 1) and x.file_size <= MAX_TXT_BYTES,
                        f"{x.filename}: 不能是文件夹、加密或异常大的 TXT")
                entry_type = stat.S_IFMT(x.external_attr >> 16)
                require(entry_type in {0, stat.S_IFREG}, f"{x.filename}: ZIP 成员不是普通 TXT")
                if strict_wire:
                    require(x.compress_type == zipfile.ZIP_DEFLATED and not x.extra and not x.comment and x.extract_version < 45,
                            f"{x.filename}: 非官方写包器的 Deflate/no-ZIP64 元数据")
                # ZipFile.read checks the CRC for every expected member, never extracts.
                c, j, ex, length = check_txt(x.filename, z.read(x), strict_wire)
                rows += c
                inversions += j
                excursions += ex
                largest = max(largest, length)
                empty += c == 0
    except (zipfile.BadZipFile, NotImplementedError, RuntimeError, EOFError, zlib.error) as e:
        raise VerificationError(f"ZIP 结构、CRC 或解码失败: {e}") from e
    return {"sha256": got, "crc_ok": True, "images": IMAGES, "rows": rows, "empty_images": empty,
            "strict_wire": strict_wire, "unsorted_score_rows": inversions,
            "derived_corner_flags": excursions, "derived_corner_max_excursion": largest}


def verify_delivery(archive, *, identity, expected_sha, expected_directory=None, strict_wire=False,
                    expected_identity_sha=None):
    """Validate without extracting or rewrapping; receipt certifies local bytes/format only."""
    folder = verify_delivery_path(archive, expected_directory)
    expected = hex_digest(expected_sha, "生产／传输")
    names, identity_sha = official_members(identity, expected_identity_sha)
    p = Path(archive)
    with stable_file(p, MAX_ZIP_BYTES) as (f, file_stat):
        meta = inspect_bytes(f, names, expected, strict_wire)
    return {"outcome": "MMD_RESULTS_DELIVERY_VERIFIED", "path": str(p.absolute()), **folder,
            "basename": "results.zip", "basename_ok": True, "layout_ok": True,
            "bytes": file_stat.st_size, "identity_sha256": identity_sha, **meta, "submitted": False}


def publish_delivery(source, *, submission_root, directory, identity, expected_sha, strict_wire=False,
                     expected_identity_sha=None):
    """Byte-copy a previously authorized source to a new final path without overwriting."""
    require(Path(directory).name == directory, "发布子目录只允许填一个目录名，不填路径")
    directory_parts(directory)
    expected = hex_digest(expected_sha, "生产／传输")
    names, _ = official_members(identity, expected_identity_sha)
    dest = Path(submission_root) / directory
    # Only create the requested single leaf, never a missing/mistyped delivery root.
    root_fd = os.open(submission_root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        try:
            os.mkdir(directory, mode=0o700, dir_fd=root_fd)
            os.fsync(root_fd)
        except FileExistsError:
            pass
        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=root_fd)
        scratch = f".results.zip.{uuid.uuid4().hex}.part"
        staged = False
        try:
            try:
                os.stat("results.zip", dir_fd=fd, follow_symlinks=False)
            except FileNotFoundError:
                pass
            else:
                raise VerificationError("目标 results.zip 已存在（同 SHA 用 verify；不同 SHA 另选方案目录）")
            with stable_file(source, MAX_ZIP_BYTES) as (f, source_stat):
                u = os.open(scratch, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=fd)
                staged = True
                with os.fdopen(u, "w+b") as o:
                    # Bounded exact byte copy; do not read an unbounded growing source.
                    left = source_stat.st_size
                    while left:
                        block = f.read(min(left, 1 << 20))
                        require(bool(block), "源 ZIP 在复制中缩短")
                        o.write(block)
                        left -= len(block)
                    require(not f.read(1), "源 ZIP 在复制中增长")
                    o.flush()
                    os.fsync(o.fileno())
                    inspect_bytes(o, names, expected, strict_wire)
            # The stable source descriptor was rechecked on exiting the copy context.
            # link() is atomic with NOREPLACE semantics on the same filesystem.
            try:
                os.link(scratch, "results.zip", src_dir_fd=fd, dst_dir_fd=fd, follow_symlinks=False)
            except FileExistsError as e:
                raise VerificationError("目标 results.zip 已由另一进程发布，本次未覆盖") from e
            os.fsync(fd)
        finally:
            try:
                if staged:
                    os.unlink(scratch, dir_fd=fd)
                    os.fsync(fd)
            finally:
                os.close(fd)
    finally:
        os.close(root_fd)
    # Independent final-name/CRC/full SHA verification through the actual published path.
    final = verify_delivery(dest / "results.zip", identity=identity, expected_sha=expected, expected_directory=directory,
                            strict_wire=strict_wire, expected_identity_sha=expected_identity_sha)
    return {**final, "outcome": "MMD_RESULTS_DELIVERY_PUBLISHED_AND_VERIFIED", "source": str(Path(source).absolute()),
            "copied_without_repacking": True, "overwrote": False}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True, dest="operation")
    v = sub.add_parser("verify", help="只读验证最终路径及其内容")
    v.add_argument("archive", type=Path, help="最终交付路径：实验编号-方案-YYYYMMDD/results.zip")
    v.add_argument("--expected-directory", help="已约定的子目录名（可选；如 229-E4-plus-W-20261220）")
    b = sub.add_parser("publish", help="路径无覆盖发布字节副本，然后验证最终文件")
    b.add_argument("--source", type=Path, required=True, help="可信生产归档或已传输到本端的临时文件（源不改名）")
    b.add_argument("--submission-root", type=Path, required=True, help="本端既存统一交付根")
    b.add_argument("--directory", required=True, help="已安排的子目录，如 229-E4-plus-W-20261220")
    for s in (v, b):
        s.add_argument("--identity", type=Path, default=DEFAULT_IDENTITY,
                       help="已固定哈希的官方名单，默认读取本工具旁的紧凑 1000 stems 名单")
        s.add_argument("--expected-sha256", required=True, help="可信的天选原包／生产回执 SHA256")
        s.add_argument("--strict-wire", action="store_true", help="标准新写包器的 LF/TXT8、有序 Deflate 无 ZIP64 合同")
    args = p.parse_args(argv)
    cfg = dict(identity=args.identity, expected_sha=args.expected_sha256, strict_wire=args.strict_wire)
    try:
        if args.operation == "verify":
            value = verify_delivery(args.archive, expected_directory=args.expected_directory, **cfg)
        else:
            value = publish_delivery(args.source, submission_root=args.submission_root, directory=args.directory, **cfg)
    except (VerificationError, OSError) as e:
        print(f"验包或发布未通过：{e}", file=sys.stderr)
        return 1
    print(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
