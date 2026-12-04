"""Compact exact CPU replay plus only the new C4 native inference source closure."""
import ast
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile
from research.r43_production.common import ROOT,OPS,RECIPE,INCOMING,read,sha


def encode(v):return json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False).encode()


def build(version,case,reports,seal):
    from r38_round8_compact import runtime,REPLAY,replay_spec
    code,functions=runtime()
    src=(ROOT/'research/r43_production/fusion.py').read_text()
    node=next(n for n in ast.parse(src).body if isinstance(n,ast.FunctionDef) and n.name=='predict_c4')
    code+=('\n\n'+ast.get_source_segment(src,node)+'\n').encode()
    functions['research/r43_production/fusion.py']=dict(sha256=sha(ROOT/'research/r43_production/fusion.py'),functions=['predict_c4'])
    replay=REPLAY.replace('from runtime import Box,nms,local_nms,predict','from runtime import Box,nms,local_nms,predict_c4')
    replay=replay.replace("rows=predict(per,spec['weights'],{k:v[s] for k,v in new.items()},spec['additions'],per[16],per[17],head)",
                          "rows=predict_c4(per,spec['weights'],{k:v[s] for k,v in new.items()},spec['case'],head)")
    spec=replay_spec('V26',reports)
    needed=set(case['additions'])|{'C4'}
    f=read(RECIPE);old=read(ROOT/'mmd_r38_round8_production.json')
    spec.update(version=version,freeze_sha256=seal['recipe_sha256'],case=case)
    spec.pop('additions')
    spec['new']={n:dict(path=('runs/ops/r43-production/cache/C4-Test1000' if n=='C4' else old['test_assets'][n]['path'])+'/candidates.json.gz',
                        sha256=reports[n]['candidate_sha256']) for n in sorted(needed)}
    files={'runtime.py':code,'replay.py':replay.encode(),'replay.json':encode(spec),'recipes.json':RECIPE.read_bytes(),
        'function_sources.json':encode(functions),'production_sources.json':(ROOT/'research/r38_round8/production_sources.json').read_bytes(),
        'LICENSE':(ROOT/'LICENSE').read_bytes(),'requirements-cpu.txt':b'numpy==1.26.4\nensemble-boxes==1.0.11\nscikit-learn==1.7.2\njoblib==1.6.0\nthreadpoolctl\n',
        'requirements-gpu.txt':b'torch==2.7.1+cu128\ntorchvision==0.22.1+cu128\nnumpy==2.2.6\nPillow==12.3.0\nPyYAML==6.0.4\nfaster-coco-eval==1.8.1\nscipy\ntensorboard\n',
        'native_runtime.py':(ROOT/'research/r43_production/native_runtime.py').read_bytes(),
        'r12_deim_transforms.py':(ROOT/'r12_deim_transforms.py').read_bytes(),
        'configs/C4.yml':(INCOMING/'train/effective_config.yml').read_bytes(),
        'model_records.json':encode({n:dict(checkpoint_sha256=r['checkpoint_sha256'],candidate_sha256=r['candidate_sha256'],
                    contract=r['contract']) for n,r in reports.items() if n in needed}),
        'native_source_manifest.json':encode(dict(archive_sha256=seal['source_archive_sha256'],source_files=seal['source_files']))}
    source=OPS/'source/DEIM'
    for p in source.rglob('*'):
        rel=p.relative_to(source).as_posix()
        if p.is_file() and ((rel.startswith('engine/') and rel.endswith('.py')) or rel=='LICENSE'):
            files['vendor/deim/'+rel]=p.read_bytes()
    files['README.md']=(f'# {version}: experimental C4 production\n\n'
        f"Recipe: {json.dumps(case,ensure_ascii=False)}\n\n"
        'Exact offline replay: `python replay.py --assets-root C:/Users/96451/projects/mmd --output NEW/results.zip`. '
        'Install the pinned CPU environment and restore the external SHA-bound native candidates, official identity, '
        '4000 W-view files and original full RealCredit deployment head listed in replay.json. '
        'All 1000 TXT payloads were compared with the produced results. ZIP timestamps may differ.\n\n'
        'The only newly inferred detector is C4, using the verified Final100 EMA. Its native code, original effective '
        'config and pinned DEIM engine/license are included. Rebuild only if the native cache is absent: '
        '`python native_runtime.py --checkpoint epoch100.pth --test-root DATA/Test1000 --identity identity.json --output NEW/C4`. '
        'Prior detectors and C3/Best/Final caches are inherited frozen external inputs; their model/source/checkpoint '
        'identities are recorded rather than bundling redundant engines, tensors or datasets.\n\n'
        'Weights, candidate caches, head files and competition images are external artifacts. No training, tuning, '
        'Test evaluation or automatic submission is performed. Submit this results.zip with this paired project_version.zip manually.\n').encode()
    assert not any(n.endswith(('.zip','.gz','.pth','.pt','.joblib')) for n in files)
    return files
