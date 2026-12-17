"""Use archived C-3R identities. Never regenerate the MILP partition."""
import hashlib
import json
from pathlib import Path


def get_a(annotations, scene_file, manifest):
    train = json.loads(annotations.read_text())
    groups = json.loads(scene_file.read_text())['scene_groups']
    names = set(manifest.read_text().splitlines())
    key = {i['id']: groups[Path(i['file_name']).stem] for i in train['images']
           if Path(i['file_name']).stem in names}
    sub = dict(train, images=[i for i in train['images'] if i['id'] in key],
               annotations=[a for a in train['annotations'] if a['image_id'] in key])
    digest = hashlib.sha256((json.dumps(sub, indent=2)+'\n').encode()).hexdigest()
    assert digest == '69f8802e854f4fb58b7cc062e6b04bbb57aa93d2f27dcb5d9896e55c9f661665', digest
    return sub, key
