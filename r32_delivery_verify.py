"""Verify received R32 submission packages on the Mac; checks legality, not performance."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from r14_test_identity import IDENTITY_SHA256
from r4b_submission import verify_package


def check(root, validation, identity, freeze):
    def require(value, msg):
        if not value:
            raise ValueError(msg)
    def digest(path):
        with path.open('rb') as f:
            h = sha256()
            for buf in iter(lambda: f.read(4 << 20), b''):
                h.update(buf)
            return h.hexdigest()
    raw = identity.read_bytes()
    require(sha256(raw).hexdigest() == IDENTITY_SHA256, 'Sealed ID manifest differs')
    ids = json.loads(raw)['official_visible_ids']
    names = {PurePosixPath(s).stem + '.txt' for s in ids}
    v = json.loads(validation.read_bytes()); version = v['version']
    require(v['exit_code'] == 0 and v['images'] == len(names) == 1000 and v['v12_rows_match']
            and v['production_rows_match'], 'Windows validation failed')
    out = {}
    for fn, key in [('results.zip', 'results_sha256'), ('project_version.zip', 'project_sha256')]:
        p = root / fn
        h = digest(p)
        require(h == v[key], f'{fn}: transport SHA differs')
        out[fn] = {'path': str(p.resolve()), 'bytes': p.stat().st_size, 'sha256': h}
    prefix, files = verify_package(root / 'project_version.zip')
    require(prefix == version, 'Wrong project version')
    with ZipFile(root / 'project_version.zip') as z:
        require(len(set(z.namelist())) == len(z.namelist()), 'Duplicate project entry')
        manifest = json.loads(z.read(prefix + '/submission_manifest.json'))
        require(manifest['manual_submission_only'] is True and manifest['archive_sha256'] == v['results_sha256']
                and manifest['version'] == version and manifest['images'] == 1000, 'Manifest differs')
        require(z.read(prefix + '/r32_freeze.json') == freeze.read_bytes() and digest(freeze) == manifest['freeze_sha256'], 'Recipe differs')
        require(json.loads(z.read(prefix + '/test_ids.json')) == ids, 'Code package ID list differs')
    with ZipFile(root / 'results.zip') as z:
        require(z.testzip() is None and len(z.namelist()) == 1000 and set(z.namelist()) == names,
                'Corrupt ZIP or incorrect image set')
        count = 0
        max_corner_excursion = 0.0
        initial_corner_flags = 0
        # The actual six wire fields have strict bounds (PDF p.4; e05 valid_box).
        # xyxy is derived, not serialized. WBF 1.0.9 accumulates weights/coords
        # in FP32, then the text writer rounds normalized xywh to eight places.
        # Keep the original stricter diagnostic visible. Reject excursions above
        # two FP32 unit-scale ulps plus the maximum center/half-width decimal error.
        corner_sanity = 2 * 2**-23 + 0.75e-8
        for n in sorted(names):
            rows = z.read(n).decode('utf-8').splitlines()
            require(len(rows) <= 100, 'More than 100 detections: ' + n)
            for row in rows:
                c, x, y, w, h, score = row.split()
                require(c in tuple(map(str, range(12))), 'Invalid class: ' + n)
                x, y, w, h, score = map(float, (x,y,w,h,score))
                require(all(math.isfinite(k) and 0 <= k <= 1 for k in (x,y,w,h,score)) and w*h > 0, 'Invalid row: ' + n)
                excursion = max(0., w/2-x, h/2-y, x+w/2-1, y+h/2-1)
                initial_corner_flags += excursion > 1e-7
                max_corner_excursion = max(max_corner_excursion, excursion)
                require(excursion <= corner_sanity, 'Derived corner exceeds FP32/decimal roundoff: ' + n)
            count += len(rows)
    require(count == manifest['boxes'], 'Different number of serialized rows')
    return dict(version=version, crc_ok=True, transport_sha256_ok=True, project_files=files,
                images=1000, boxes=count, classes_allowed=12, max_boxes_contract=100, artifacts=out,
                serialized_field_violations=0, derived_corner_max_excursion=max_corner_excursion,
                derived_corner_sanity_bound=corner_sanity, derived_corner_over_1e_7=initial_corner_flags)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('root', 'validation', 'identity', 'freeze'):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    print(json.dumps(check(a.root, a.validation, a.identity, a.freeze), indent=2))
