"""Publish only complete gzip JSON records; never a visible partial forensic audit."""
import gzip
import io
import json
import os
import uuid


def write_audit(path, value):
    tmp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        with tmp.open('xb') as raw:
            with gzip.GzipFile(fileobj=raw, mode='wb', filename='', mtime=0) as z:
                with io.TextIOWrapper(z, encoding='utf-8') as f:
                    json.dump(value, f, separators=(',', ':'), allow_nan=False)
            raw.flush()
            os.fsync(raw.fileno())
        assert not path.exists()
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
