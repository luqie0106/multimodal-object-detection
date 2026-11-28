"""Record Mac-downloaded official weights for exact incremental Windows transfer."""
import argparse
import hashlib
import json
from pathlib import Path

from r11_deim import ROOT, write_json
from r4b_collect_candidates import digest


def manifest(family):
    recipe=ROOT/('mmd_r11_deim.json' if family=='deim' else 'mmd_r12_rfdetr.json')
    plan=json.loads(recipe.read_bytes());root=ROOT/'weights/pretrained'/('deim' if family=='deim' else 'rfdetr')
    records={}
    for key,spec in plan['weights'].items():
        if family=='deim':
            path=root/f'deim_{key.lower()}_coco.pth';url=spec
        else:
            path=root/spec['filename'];url=spec['url']
            if hashlib.md5(path.read_bytes()).hexdigest()!=spec['md5']:raise ValueError('Official RF MD5 mismatch: '+key)
        records[key]={'url':url,'path':path.relative_to(ROOT).as_posix(),'sha256':digest(path),'bytes':path.stat().st_size}
    result={'commit':plan.get('commit',plan.get('source_commit')),'weights':records,'download_host':'Mac','source_recipe_sha256':digest(recipe)}
    write_json(root/'local_weights.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--family',choices=('deim','rf'),required=True)
    manifest(p.parse_args().family)
