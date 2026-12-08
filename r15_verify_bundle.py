"""Verify an independently pulled R15 stage without datasets, models or scoring."""
import argparse
import hashlib
import json
from pathlib import Path, PureWindowsPath
import re


def legacy_stages_snapshot(folder, index, name, actual):
    """Verify the pre-delivery snapshot left by the old two-pass Windows writer.

    The terminal PowerShell pass adds the delivery result to stages.json, then
    records its final hash under the POSIX key. Never prefer one conflicting
    hash silently: the old bytes must also be exactly reconstructible.
    """
    if name != 'evidence\\stages.json' or index['files'].get('evidence/stages.json') != actual:
        raise ValueError('Conflicting size/SHA256: ' + name)
    raw = (folder / 'evidence/stages.json').read_bytes()
    label = index['config']['id'] + '-deliver'
    stages = json.loads(raw)
    result = stages[label]
    if result.get('success') is not True or result.get('code') != 0 or result.get('cleanup') is not True:
        raise ValueError('Delivery stage is not successfully completed')
    # PowerShell's flat stage record, preserving every other byte (including CRLF).
    pattern = (rb'(?m)^  ' + re.escape(json.dumps(label).encode())
               + rb': \{\r?\n(?:    [^\r\n]*\r?\n)*  \}(?:,\r?\n|\r?\n)')
    matches = list(re.finditer(pattern, raw))
    if len(matches) != 1: raise ValueError('Cannot reconstruct pre-delivery stages snapshot')
    match = matches[0]
    before, after = raw[:match.start()], raw[match.end():]
    if not match.group().endswith((b',\r\n', b',\n')):
        before = re.sub(rb',(?=\r?\n$)', b'', before)
    previous = before + after
    del stages[label]
    if json.loads(previous) != stages: raise ValueError('Pre-delivery stages reconstruction differs')
    return {'bytes': len(previous), 'sha256': hashlib.sha256(previous).hexdigest()}


def verify(folder):
    folder = folder.resolve()
    original = (folder / 'artifact_index.json').read_bytes()
    index = json.loads(original)
    if index['state'] != 'completed' or (folder / 'exit_code.txt').read_text().strip() != '0':
        raise ValueError('Stage is not successfully completed')
    verified = {}
    legacy = []
    for name, record in index['files'].items():
        relative = name.replace('\\', '/')
        if PureWindowsPath(name).anchor or '..' in relative.split('/'):
            raise ValueError('Manifest path is not bundle-relative: ' + name)
        path = (folder / relative).resolve()
        if not path.is_relative_to(folder): raise ValueError('Manifest path escapes bundle')
        if not path.is_file(): raise FileNotFoundError(path)
        size = path.stat().st_size
        if size != record['bytes'] and name != 'evidence\\stages.json':
            raise ValueError('Size differs: ' + name)
        h = hashlib.sha256()
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''): h.update(chunk)
        actual = {'bytes': size, 'sha256': h.hexdigest()}
        if actual != record:
            if name != 'evidence\\stages.json': raise ValueError('SHA256 differs: ' + name)
            previous = legacy_stages_snapshot(folder, index, name, actual)
            if previous != record: raise ValueError('Pre-delivery size/SHA256 differs: ' + name)
            legacy.append({'entry': name, 'previous': previous, 'final': actual})
        verified[relative] = actual
    return {'verified': True, 'files': len(verified), 'bytes': sum(r['bytes'] for r in verified.values()),
            'manifest_entries': len(index['files']), 'legacy_snapshots_verified': legacy,
            'artifact_index_sha256': hashlib.sha256(original).hexdigest(), 'folder': str(folder)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('folder', type=Path)
    print(json.dumps(verify(parser.parse_args().folder)))
