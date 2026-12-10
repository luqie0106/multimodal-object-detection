"""CPU comparison with the actual pinned COCO converter, no model or image decode."""
import argparse
import ast
import json
from pathlib import Path
from types import SimpleNamespace


def main(a):
    import torch
    from PIL import Image
    from research.heterogeneous_kd.audit_cache import native_gt_boxes
    from research.heterogeneous_kd.cache import sha256_file, TRAIN_MANIFEST_SHA256
    if sha256_file(a.annotations) != TRAIN_MANIFEST_SHA256:
        raise ValueError('Train1400 annotation identity')
    import hashlib
    import zipfile
    from research.rpsb_detect_admission import SOURCE_ARCHIVE_REL, EXPECTED_SOURCE_ARCHIVE_SHA256
    archive = a.root / SOURCE_ARCHIVE_REL
    if sha256_file(archive) != EXPECTED_SOURCE_ARCHIVE_SHA256:
        raise ValueError('pinned upstream archive identity')
    with zipfile.ZipFile(archive) as z:
        member = next(n for n in z.namelist() if n.endswith('/engine/data/dataset/coco_dataset.py'))
        if hashlib.sha256(z.read(member)).hexdigest() != sha256_file(a.native_source):
            raise ValueError('native converter differs from pinned archive')
    # Execute the unchanged converter class from the real staged upstream file.
    # Isolate unrelated COCO registration/mask imports; masks are disabled here.
    tree = ast.parse(a.native_source.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'ConvertCocoPolysToMask')
    ns = {'torch': torch, 'Image': Image}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(a.native_source), 'exec'), ns)
    convert = ns['ConvertCocoPolysToMask'](return_masks=False)
    data = json.loads(a.annotations.read_text())
    rows = {im['id']: [] for im in data['images']}
    for row in data['annotations']:
        rows[row['image_id']].append(row)
    gt_count = 0
    for im in data['images']:
        annotations = rows[im['id']]
        _, native = convert(SimpleNamespace(size=(im['width'], im['height'])),
                            {'image_id': im['id'], 'annotations': annotations})
        actual = native_gt_boxes(annotations, im['width'], im['height'], torch)
        expected = native['boxes'] / torch.tensor([im['width'], im['height']] * 2, dtype=torch.float32)
        assert len(expected) == len(annotations), 'native dropped a frozen GT'
        assert torch.equal(actual, expected), f'GT conversion mismatch: {im["id"]}'
        assert native['labels'].tolist() == [r['category_id'] for r in annotations]
        gt_count += len(actual)
    result = {'status': 'passed', 'images': len(data['images']), 'gt': gt_count,
              'native_converter_box_and_label_exact': True, 'dropped_gt': 0,
              'native_source_sha256': sha256_file(a.native_source),
              'audit_source_sha256': sha256_file(Path(__file__).with_name('audit_cache.py')),
              'cuda_initialized': torch.cuda.is_initialized(),
              'scope': 'Actual upstream class isolated from unrelated imports; image size metadata only, no image decode or masks.'}
    a.out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--native-source', type=Path, required=True)
    p.add_argument('--annotations', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    main(p.parse_args())
