"""Read-only accounting on the frozen arm outputs. No retrieval, intervention or new prediction."""
import os,sys
from pathlib import Path
from collections import Counter
root=Path.cwd()
src=Path(__file__).resolve().parent
out=root/'runs/research/kiro-memory/m1-h600'
sys.path.insert(0,str(src/'research/kiro/memory'))
import memory as M
C,V,R,B=M.G.setup(os.environ['SAMG1'])
import r38_r39_evaluate as E
from e05_competition_eval import top_predictions
from r15_score import read
spec,stems,_,dims,scene,fold=C.h600(root,C.load_protocol())
truth=C.truth(root,spec,stems)
mem=read(out/'memory.json')['images']
groups=root/'runs/val/mmd-r4a-scene-reviewed.json'
shared=B.shared_flags(groups,stems,root)
r4a=read(groups)['scene_groups']
hg1=read(root/'runs/research/kiro-hedge-hg1-20261213-01/hg1-h600/report.json')
report=read(out/'report.json')
def coverage(ids):
    nb=[n for s in ids for n in mem[s]['neighbours']]
    return dict(images=len(ids),gt=sum(len(truth[s]) for s in ids),neighbour_images=sum(bool(mem[s]['neighbours']) for s in ids),
        pairs=len(nb),train_stems=len({n['train'] for n in nb}),train_boxes=sum(n['labels'] for n in nb),
        verified=sum(n['verified'] for n in nb),object_images=sum(bool(mem[s]['objects']) for s in ids),
        objects=sum(len(mem[s]['objects']) for s in ids),scene_groups=len({r4a[s.casefold()] for s in ids}),
        same_group_pairs=sum(r4a[n['train'].casefold()]==r4a[s.casefold()] for s in ids for n in mem[s]['neighbours']))
slices={'shared':[s for s in stems if shared[s]], 'new':[s for s in stems if not shared[s]]}
diag={'coverage':{k:coverage(ids) for k,ids in dict(all=stems,**slices).items()},'pools':{},'memory_sha256':C.sha(out/'memory.json'),'report_sha256':C.sha(out/'report.json')}
def added(ref,alt):
    active=[s for s in stems if ref[s]!=alt[s]]
    flags={};n=d=0
    for s in active:
        bank=Counter(ref[s]); f=[]
        for box in alt[s]:
            f.append(bank[box]==0)
            if not f[-1]: bank[box]-=1
        flags[s]=f;n+=sum(f);d+=sum(bank.values())
    def alltp(z):
        return M.G.accounting(truth,z,{s:[True]*len(z[s]) for s in active},active)
    new=M.G.accounting(truth,alt,flags,active)
    a,b=alltp(ref),alltp(alt)
    return dict(images=len(active),added=n,displaced=d,by_iou={k:dict(added_tp=v,added_fp=n-v,net_tp=b[k]-a[k],net_fp=n-d-(b[k]-a[k])) for k,v in new.items()})
for pool,z in report['sources'].items():
    arms=z['arms']
    assert len(arms)==13
    anchors={}
    for arm in ('REF','HS'):
        a=arms[arm]['metrics'];b=hg1['sources'][pool]['arms'][arm]['metrics']
        assert a==b
        anchors[arm]={'metrics_exact':True,'mAP_delta_pp':100*(a['mAP50-95']-b['mAP50-95'])}
    directory=out/'predictions'/pool
    cache={k:C.sha(directory/(k+'.json.gz')) for k in arms}
    load=lambda k:E.unpack(read(directory/(k+'.json.gz')))
    ref={s:top_predictions(boxes) for s,boxes in load('REF').items()}
    hs=load('HS')
    mg=load('MG')
    moves={s:sum(x.xywh!=y.xywh for x,y in zip(ref[s],mg[s])) for s in stems}
    assert all([(b.category,b.confidence) for b in ref[s]]==[(b.category,b.confidence) for b in mg[s]] for s in stems)
    p=dict(hg1=anchors,cache_sha256=cache,MG_changes={k:sum(moves[s] for s in ids) for k,ids in dict(all=stems,**slices).items()},
           MR_vs_REF=added(ref,load('MR')),MR_HS_vs_HS=added(hs,load('MR_HS')),strata={k:{} for k in slices})
    for arm in ['REF','HS']+[k for k in arms if k not in ('REF','HS')]:
        x=load(arm) if arm not in ('REF','HS') else {'REF':ref,'HS':hs}[arm]
        base='HS' if arm.endswith('_HS') or arm=='HS' else 'REF'
        compare=hs if base=='HS' else ref
        for k,ids in slices.items():
            changed=sum(x[s]!=compare[s] for s in ids)
            if arm!=base and not changed: score=p['strata'][k][base]['mAP']
            else: score=E.metrics({s:truth[s] for s in ids},{s:x[s] for s in ids})['mAP50-95']
            diff=0 if arm==base else 100*(score-p['strata'][k][base]['mAP'])
            p['strata'][k][arm]=dict(mAP=score,changed_images=changed,delta_pp=diff)
    diag['pools'][pool]=p
C.write_json(out/'diagnostics.json',diag)
