"""Minimal offline replay package; copy only executed numerical functions and one model source tree."""
import ast
import hashlib
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile
from r38_round8_production_contracts import ROOT,OPS,FREEZE,sha,read


FUNCTIONS={
    'e05_competition_eval.py':['Box','valid_box','top_predictions'],
    'postproc_eval.py':['above_cutoff','class_aware_top','fuse','submit'],
    'r9_cpu/util.py':['arr','iou_matrix'],
    'r9_cpu/d2_rt_duplicates_lib.py':['nms'],
    'r38_r39_credit.py':['context','credit','features','credited'],
    'r38_round8_fusion.py':['predict'],
}


def runtime():
    text='from dataclasses import dataclass\nfrom collections import Counter\nimport numpy as np\n'
    text+='CLASSES = '+repr(tuple(read(ROOT/'research/r38_round8/production_sources.json')['postprocessing'].get('classes', ['person','boat','animal','seat','sign','bicycle','car','ball','light','garbage can','uav','tricycle'])))+'\n'
    text+="MAX_BOXES=100\nPRIMARY='.001'\nCUTOFF=float(np.float32(.001))\nTS=(.5,.75,.9,.95)\n"
    identities={}
    for file,names in FUNCTIONS.items():
        data=(ROOT/file).read_text();tree=ast.parse(data);lines=data.splitlines(keepends=True)
        identities[file]=dict(sha256=sha(ROOT/file),functions=names)
        for name in names:
            node=next(n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name==name)
            first=min([node.lineno]+[d.lineno for d in node.decorator_list])-1
            code=''.join(lines[first:node.end_lineno])
            # Remove only local import statements resolved in this single module.
            kept=[]
            for line in code.splitlines():
                if line.strip().startswith(('from postproc_eval import','from r38_r39_credit import','from r9_cpu.d2_rt_duplicates_lib import')):continue
                kept.append(line)
            text+='\n\n'+'\n'.join(kept)+'\n'
    source=(ROOT/'r29_astra_core.py').read_text();node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='nms')
    code=ast.get_source_segment(source,node).replace('def nms(', 'def local_nms(',1)
    text+='\n\n'+code+'\n';identities['r29_astra_core.py']=dict(sha256=sha(ROOT/'r29_astra_core.py'),functions=['nms as local_nms'])
    compile(text,'runtime.py','exec')
    return text.encode(),identities


REPLAY=r'''"""Offline reproduction from external SHA-bound native caches; no labels or tuning."""
import argparse,gzip,hashlib,json
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import joblib
from threadpoolctl import threadpool_limits
from runtime import Box,nms,local_nms,predict

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(4<<20),b''):h.update(b)
 return h.hexdigest()
def read(p):
 with (gzip.open if str(p).endswith('.gz') else open)(p,'rt',encoding='utf-8-sig') as f:return json.load(f)
def checked(root,r):
 p=root/r['path'];assert sha(p)==r['sha256'],str(p);return p
def unpack(d):return {s:[Box(int(r[0]),tuple(r[1:5]),float(r[5])) for r in rows] for s,rows in d.items()}
def text(rows):return ''.join(f'{b.category} '+' '.join(f'{x:.8f}' for x in (*b.xywh,b.confidence))+'\n' for b in rows).encode()
def main():
 p=argparse.ArgumentParser();p.add_argument('--assets-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 here=Path(__file__).resolve().parent;spec=read(here/'replay.json');root=a.assets_root
 identity=read(checked(root,spec['identity']));stems=[Path(n).stem for n in identity['official_visible_ids']]
 banks=[unpack(read(checked(root,r))) for r in spec['baseline']]
 new={k:unpack(read(checked(root,r))) for k,r in spec['new'].items()}
 head=joblib.load(checked(root,spec['head']));assert head.n_features_in_==32
 index=read(checked(root,spec['W_index']));binding=spec['W_binding']
 assert len(index['shards'])==4000
 assert not a.output.exists();a.output.parent.mkdir(parents=True,exist_ok=True)
 with threadpool_limits(limits=2),ZipFile(a.output,'w',ZIP_DEFLATED) as z:
  for s in stems:
   per=[b[s] for b in banks]
   local=[]
   for k in range(4):
    path=root/spec['W_views']/(s+'/'+str(k)+'.json.gz');assert sha(path)==index['shards'][s+'/'+str(k)]
    v=read(path);assert v['binding']==binding and v['stem']==s and v['view']==k
    local+=unpack({'s':v['accepted']})['s']
   per=per[:12]+[nms(x,.7) for x in per[12:15]]+[local_nms(per[15]+local_nms(local,.7),.7)]+[nms(x,.7) for x in per[16:]]
   rows=predict(per,spec['weights'],{k:v[s] for k,v in new.items()},spec['additions'],per[16],per[17],head)
   z.writestr(s+'.txt',text(rows))
 print('Produced',a.output,'SHA256',sha(a.output),'1000 images; compare TXT contents, ZIP timestamps may differ')
if __name__=='__main__':main()
'''


def files(parent_reports):
    code,identities=runtime()
    result={'runtime.py':code,'replay.py':REPLAY.encode(),'LICENSE':(ROOT/'LICENSE').read_bytes(),
        'mmd_r38_round8_production.json':(ROOT/'mmd_r38_round8_production.json').read_bytes(),
        'production_sources.json':(ROOT/'research/r38_round8/production_sources.json').read_bytes(),
        'function_sources.json':json.dumps(identities,indent=2).encode(),
        'requirements-cpu.txt':b'numpy==1.26.4\nensemble-boxes==1.0.11\nscikit-learn==1.7.2\njoblib==1.6.0\nthreadpoolctl\n',
        'requirements-gpu.txt':b'torch==2.7.1+cu128\ntorchvision==0.22.1+cu128\ntransformers==4.51.3\nPillow==12.3.0\nnumpy==2.2.6\nPyYAML\nscipy\nfaster-coco-eval\ntimm\n',
        'native_export.py':(ROOT/'r38_round8_compact_export.py').read_bytes()}
    archive=ROOT/'runs/ops/r15-research/deimv2/DEIMv2-f005f50ce565e63f6c298feccb51901a98c3d035.zip'
    assert sha(archive)=='cb9ad7c72b25ab22388c30631ded5a2ffaf54e897bdd421777d3a482923e5a9e'
    with ZipFile(archive) as z:
        for n in z.namelist():
            parts=PurePosixPath(n).parts
            if len(parts)<2:continue
            rel='/'.join(parts[1:])
            if (rel.startswith('engine/') and rel.endswith('.py')) or rel.lower() in ('license','license.txt'):
                result['vendor/deimv2/'+rel]=z.read(n)
    result['vendor/deimv2/engine/backbone/dinov3/layers/block.py']=(OPS/'incoming/block.py').read_bytes()
    for n in ('deimv2_rgbir_model.py','dfine_rgbir.py'):
        result[n]=(ROOT/'tools/route2_frozen'/n).read_bytes()
    result['r12_deim_transforms.py']=(ROOT/'r12_deim_transforms.py').read_bytes()
    result['configs/C3.yml']=(ROOT/'runs/ops/r38-c3/train/effective_config.yml').read_bytes()
    result['configs/Round8.yml']=(ROOT/'research/round8/sources/effective_config.yml').read_bytes()
    result['model_records.json']=json.dumps({p:{'checkpoint_sha256':r['checkpoint_sha256'],'checkpoint_epoch':r['checkpoint_epoch'],
        'loaded_ema_sha256':r['provenance']['loaded_ema_sha256'],'contract':r['contract'],'runtime':r['provenance']['runtime']} for p,r in parent_reports.items()},indent=2).encode()
    assert len(result)<800 and not any(n.endswith(('.zip','.gz','.pth','.pt','.joblib')) for n in result)
    return result


def replay_spec(version,reports):
    f=read(ROOT/'mmd_r38_round8_production.json');s=read(ROOT/'research/r38_round8/production_sources.json')
    old=read(ROOT/'mmd_r29_production_assets.json');r34=read(ROOT/'mmd_r34_production.json')
    baseline=[dict(path=r.get('path') or old['source_roots'][r['root']]+'/'+r['id']+'.json.gz',sha256=r['sha256']) for r in old['members']]
    baseline += [r34['cached_sources'][p] for p in ('R6','R7','XFinal')]
    full=read(ROOT/r34['native_cache']/'report.json')
    baseline.append(dict(path=r34['native_cache']+'/candidates.json.gz',sha256=full['candidate_sha256']))
    job='runs/val/mmd-r29-production/v12-v13-01';index=read(ROOT/job/'shared/index.json')
    return dict(version=version,freeze_sha256=FREEZE,baseline=baseline,
        new={p:dict(path=f['test_assets'][p]['path']+'/candidates.json.gz',sha256=reports[p]['candidate_sha256']) for p in f['versions'][version]['additions']},
        identity=dict(path=old['test_identity'],sha256=old['test_identity_sha256']),
        head=s['postprocessing']['head'],W_index=dict(path=job+'/shared/index.json',sha256=sha(ROOT/job/'shared/index.json')),
        W_views=job+'/shared/views',W_binding=index['binding'],weights=[r['weight'] for r in s['ordered_baseline']],additions=f['versions'][version]['additions'])
