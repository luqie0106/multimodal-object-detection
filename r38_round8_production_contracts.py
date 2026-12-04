"""Production execution binding, separate from the immutable V24--V27 recipe."""
from pathlib import Path
import hashlib
import json
import gzip

ROOT = Path(__file__).resolve().parent
FREEZE = 'f97c1937166a7f2deca61a4cc5fac49ca5140af184a48a7106c471c02d2ef5e7'
IDENTITY = '247dc78ba0ae15b9653ab25dec60cef3ef8b2efdd58acbc272852609dd971931'
OPS = ROOT/'runs/ops/r38-round8-production'
CLASSES = 'person boat animal seat sign bicycle car ball light'.split()+['garbage can','uav','tricycle']


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()


def read(path):
    p=Path(path)
    with (gzip.open if p.suffix=='.gz' else open)(p,'rt',encoding='utf-8-sig') as f:
        def pairs(items):
            d=dict(items)
            if len(d)!=len(items):raise ValueError('Duplicate JSON keys')
            return d
        return json.load(f,object_pairs_hook=pairs)


def checked(path,digest):
    p=Path(path)
    if sha(p)!=digest:raise ValueError('SHA mismatch: '+str(p))
    return p


def save(path,value):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    raw=json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2).encode()
    if p.suffix=='.gz':raw=gzip.compress(raw,mtime=0)
    tmp=p.with_name(p.name+'.tmp');tmp.write_bytes(raw);tmp.replace(p)


def load():
    f=read(checked(ROOT/'mmd_r38_round8_production.json',FREEZE))
    assert f['state']=='frozen' and list(f['versions'])==['V24','V25','V26','V27']
    s=read(checked(ROOT/f['production_sources']['path'],f['production_sources']['sha256']))
    for n,h in f['code'].items():checked(ROOT/n,h)
    return f,s


def official():
    p=checked(ROOT/'runs/data/mmd-test1000-identity/identity.json',IDENTITY)
    d=read(p);ids=d['official_visible_ids'];stems=[Path(n).stem for n in ids]
    assert len(stems)==len(set(stems))==1000 and ids==sorted(set(ids))
    return d,ids,stems


def candidate_contract(parent):
    return dict(parent=parent,precision='FP32',batch=1,input_size=[1024,1024] if parent=='C3' else [1280,1280],
        modalities=['RGB'] if parent=='C3' else ['RGB','IR-RGB-replicated'],
        normalization='ImageNet before model' if parent=='C3' else 'ImageNet RGB inside model; raw IR',
        resize='direct-square',native_topk=300,nms=False,top100=False,ir_override='none',score_threshold=0,
        coordinates='clipped-original-normalized-cxcywh',class_order=CLASSES)


def validate_candidate(parent,directory):
    f,s=load();_,ids,stems=official();p=Path(directory);r=read(p/'report.json')
    assert r['schema']=='mmd-r38-round8-test-native-v1' and r['status']=='complete'
    assert r['split']=='Test1000' and r['images']==1000 and r['image_stems']==stems
    assert r['freeze_sha256']==FREEZE and r['test_identity_sha256']==IDENTITY
    assert r['checkpoint_sha256']==s['checkpoints'][parent]['sha256']
    assert r['contract']==candidate_contract(parent) and r['checkpoint_epoch']==s['checkpoints'][parent]['epoch']
    checked(p/'candidates.json.gz',r['candidate_sha256']);checked(p/'index.json',r['index_sha256'])
    raw=read(p/'candidates.json.gz');index=read(p/'index.json');identity,_,_=official()
    assert list(raw)==stems and set(index)==set(stems)
    from r32_route2_export import rows_ok,fp
    for name,stem in zip(ids,stems):
        rows_ok(raw[stem]);v=index[stem]
        expected=[identity['files'][name]['sha256']]
        if parent!='C3':expected.append(identity['files']['infrared/'+Path(name).name]['sha256'])
        assert v['input_sha256']==expected and v['rows_sha256']==fp(raw[stem]) and v['rows']==len(raw[stem])
    assert sum(map(len,raw.values()))==r['rows']
    return r,raw
