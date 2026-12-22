"""After the blind OmDet CPU rows were stored, measure them against A-fit F/R/D B700 raw geometry."""
from collections import Counter,defaultdict
from pathlib import Path
import gzip,json,sys
import numpy as np
from omdet_probe import ROOT,D,pin,need,emit,frames
P={
'B':('c3r-20261214a/B.json','3a5e334c61ebf374c2dd00e3213503171b71564f71c5ac66ea538074ce12a34a'),
'F':('r19-lf-e0-20261215a/inputs/B.json','75abddeb667e48ec0f2065b59aae091b17f530c2e5cbe535092d7d3c433f0ddc'),
'R':('r20-lgf-20261215a/R/B.json.gz','a302bed6aabf1ddbc8f37e049430acd7bcfe398435ab6129f07fc2177f4c84c7'),
'D':('r20-lgf-20261215a/D/B.json.gz','51e15e9dd2259de5e5b1b3ad8bacc86d9e7fd43e44a0dd38436a89a252db9cb0')}
def raw(k):
    s,h=P[k];p=ROOT/'runs/research'/s
    pin(p,h)
    with (gzip.open(p,'rt') if p.suffix=='.gz' else p.open()) as f:return json.load(f)
def loc(a):
    return np.column_stack((a[:,:2]-a[:,2:]/2,a[:,:2]+a[:,2:]/2))
def mat(g,x):
    i=np.maximum(0,np.minimum(g[:,None,2:],x[None,:,2:])-np.maximum(g[:,None,:2],x[None,:,:2])).prod(-1)
    d=np.maximum(0,g[:,2:]-g[:,:2]).prod(-1)[:,None]+np.maximum(0,x[:,2:]-x[:,:2]).prod(-1)[None,:]-i
    return i/np.maximum(1e-15,d)
def main(base):
    p=D/(base+'.private.json');q=D/(base+'-center-proposals.private.json');meta=D/(base+'-aggregate.json')
    need(meta.is_file(),'verified prior blind CPU completion')
    reload=json.loads((D/'cpu-reload-aggregate.json').read_text())
    need(reload['outcome']=='INDEPENDENT_EXACT_NATIVE_ROWS' and reload['gpu'] is False,'independent official weight and native-output readback')
    summary=json.loads(meta.read_text());new=json.loads(p.read_text());cent=json.loads(q.read_text());need(set(new)==set(cent) and len(new)==summary['frames'] and summary['gpu'] is False,'same actual source')
    need(set(new)=={Path(v['file_name']).stem for v in frames(32)} and len(new)==32,'frozen 32 unique scenes')
    bd=raw('B');gt=defaultdict(list);old={k:raw(k) for k in 'FRD'};old['F']=old['F']['rows']
    sp=ROOT/'runs/val/mmd-r4a-scene-reviewed.json';pin(sp,'2f81b0167c74afae5fb2ae193dafdd32b49ffa26d9dcd754158fdb5207e9deb2')
    scenes=json.loads(sp.read_bytes())['scene_groups']
    names={int(z['id']):z['name'] for z in bd['categories']}
    for z in bd['annotations']:
        if not z['iscrowd']:gt[z['image_id']].append(z)
    tables={};num=0;hard50=0
    def count(k,t,v,y,s):
        q=tables.setdefault(k,{}).setdefault(str(t),dict(gt=0,scenes=set(),classes=Counter()))
        q['gt']+=int(v.sum())
        if v.any():q['scenes'].add(str(s))
        q['classes'].update(names[i] for i in y[v])
    for im in bd['images']:
        stem=Path(im['file_name']).stem
        if stem not in new:continue
        g=gt[im['id']]
        if not g:continue
        X=np.array([z['bbox'] for z in g],float);X[:,2:]+=X[:,:2];X/=np.array([im['width'],im['height']]*2)
        y=np.array([z['category_id'] for z in g])
        v=np.concatenate([np.asarray(z[stem],float) for z in old.values()]);v=v[(v[:,3]>0)&(v[:,4]>0)]
        f=mat(X,loc(v[:,1:5]));oldmax=f.max(1);oldsame=(f*(y[:,None]==v[None,:,0])*(v[None,:,5]>=.001)).max(1)
        o=np.asarray(new[stem],float).reshape(-1,7)
        pure=mat(X,np.asarray(cent[stem],float).reshape(-1,4)).max(1) if cent[stem] else np.zeros(len(y))
        if len(o):
            i=mat(X,loc(o[:,1:5]));same=(i*(y[:,None]==o[None,:,0])).max(1); anynew=i.max(1)
        else:same=np.zeros(len(y));anynew=same
        n0=oldmax<.50;hard50+=int(n0.sum());num+=len(y)
        for t in (.50,.75,.85,.90,.95):
            gap=oldmax<t
            count('any_center_proposal',t,pure>=t,y,scenes[stem]);count('correct_native_class',t,same>=t,y,scenes[stem])
            count('old_native_any_class_gap',t,gap,y,scenes[stem]);count('center_proposal_only_vs_old_any',t,(pure>=t)&gap,y,scenes[stem])
            count('correct_source_only_vs_old_any',t,(same>=t)&gap,y,scenes[stem])
            count('correct_source_vs_old_correct_class',t,(same>=t)&(oldsame<t),y,scenes[stem])
            count('strict_old_50_blank_center_proposal',t,(pure>=t)&n0,y,scenes[stem])
            count('strict_old_50_blank_correct_class',t,(same>=t)&n0,y,scenes[stem])
            count('strict_localization_existing_old_50_geometry',t,(same>=t)&(oldmax>=.50)&gap,y,scenes[stem])
            count('typed_evidence_old_box_wrong_class_or_low_score',t,(same>=t)&(oldmax>=t)&(oldsame<t),y,scenes[stem])
            count('blind_new_geometry_without_right_class',t,(anynew>=t)&(same<t)&gap,y,scenes[stem])
    for z in tables.values():
        for x in z.values():x['scenes']=len(x['scenes'])
    result=dict(independent_load_sha256=pin(D/'cpu-reload-aggregate.json'),outcome='OMDET_B700_BLIND_INDEPENDENT_GEOMETRY',scope='B700 official A-fit F/R/D old coverage, not H600 and no final AP',images=len(new),total_gt=num,
        old_50_absent_any_class=hard50,results=tables,blind_native_sha256=pin(p),blind_proposals_sha256=pin(q),sealed_before_label_scoring=True,gpu=False)
    emit(D/(base+'-offline-audit.json'),result)
    print(json.dumps(result,allow_nan=False),flush=True)
if __name__=='__main__':main(sys.argv[1])
