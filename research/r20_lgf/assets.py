"""R20: identities shared by frozen A700 endpoints, with the C-3R split."""
import hashlib, json, os, sys
from pathlib import Path

ROOT=Path.cwd().resolve()
DIR=ROOT/'runs/research/r20-lgf-20261215a'
SRC=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
C3=ROOT/'runs/research/c3r-20261214a'
A,B,H=(C3/'A.json', C3/'B.json', ROOT/'runs/data/mmd-r11-coco/val.json')
SPLITS={'A':A, 'B':B, 'H':H}
RGB=ROOT/'datasets/Train2000/visible'
FA={k:ROOT/'runs/research/r19-lf-e0-20261215a/inputs'/f'{k}.json' for k in 'AB'}
FA['H']=C3/'fa/final_export/final_ema_h600_raw_top300.json'
RFH=ROOT/'runs/val/mmd-r12-rf-native/job-20261128-212135/result/candidates.json.gz'
XH=ROOT/'runs/ops/r28-jobs/mmd-r28-x-1024-cpu3/managed/final/candidates.json.gz'
EH=ROOT/'runs/research/ecdet_x_migration_20261209/formal-final-20261209a/final_export/final_ema_h600_raw_top300.json'
RF_LIB=ROOT/'runs/research/rf_medium_lowenc_20261211'
SCENES=ROOT/'runs/val/mmd-r4a-scene-reviewed.json'

def read(path): return json.loads(Path(path).read_bytes())

def write(path,j):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(j,allow_nan=False,indent=2,ensure_ascii=False)+'\n')
    tmp.replace(path)

def sha(path,kind='sha256'):
    d=hashlib.new(kind)
    with path.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''): d.update(b)
    return d.hexdigest()

def image_set(path): return {Path(r['file_name']).stem for r in read(path)['images']}

def link(p,target):
    p.parent.mkdir(exist_ok=True,parents=True)
    if not p.is_symlink(): p.symlink_to(target)
    assert p.resolve()==target.resolve() and p.exists(),p

def prepare():
    from e05_competition_eval import CLASSES
    from r28_deimv2 import base
    scene=read(SCENES)['scene_groups']
    sets={k:image_set(p) for k,p in SPLITS.items()}
    train=read(ROOT/'runs/data/mmd-r11-coco/train.json')
    assert sets['A'] | sets['B']=={Path(x['file_name']).stem for x in train['images']}
    assert len(set.union(*sets.values()))==2000 and not {scene[s] for s in sets['A']} & {scene[s] for s in sets['B']}
    d=read(ROOT/'mmd_r28_deimv2_x.json')
    base.verify_source(d)
    assert sha(ROOT/d['initialization']['path'])==d['initialization']['sha256']
    assert sha(ROOT/'weights/pretrained/rfdetr/rf-detr-medium.pth','md5')=='7223f764a87b863f02eb8d52bf0ce2ee'
    assert sha(RF_LIB/'runtime.py')=='3b0629bc04e263f292e1881042cb693cf77c5bec5093385a13db618f513d76a7'
    assert sha(C3/'split.json')=='d17a87e550f0bef689b9fba5b6e3b46882f6c820addfdc6b75f66f314036f2d3'
    out={}
    for name,p in SPLITS.items():
        data=read(p)
        assert [c['name'] for c in sorted(data['categories'],key=lambda c:c['id'])]==list(CLASSES)
        assert len(sets[name])==len(data['images'])==(600 if name=='H' else 700)
        assert len(data['annotations'])==dict(A=5093,B=5296,H=4028)[name]
        assert sets[name]==set(read(FA[name])['rows'])
        target=DIR/'rfdata'/name/'valid'
        link(target/'_annotations.coco.json',p)
        for im in data['images']:
            f=im['file_name']
            link(target/f,RGB/f)
        if name=='A':
            for split in SPLITS:link(DIR/'rfdata'/split/'train',target)  # RF format detection also in validate
            link(DIR/'deimdata/train.json',p)
        if name=='B': link(DIR/'deimdata/val.json',p)
        out[name]=dict(annotation=str(p),sha=sha(p),images=len(sets[name]),scenes=len({scene[s] for s in sets[name]}),
                       gt=len(data['annotations']),F_A=str(FA[name]),raw_sha=sha(FA[name]))
    for p in (RFH,XH,EH): assert p.is_file()
    write(DIR/'assets.json',out)
    print(out)

if __name__=='__main__': prepare()
