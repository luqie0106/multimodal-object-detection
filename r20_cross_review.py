"""R20 incremental review of saved outputs; CPU only, no fusion search."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import json,time,resource
from pathlib import Path
from collections import defaultdict
import numpy as np
import r14_astra_research as R
import r15_score as P
from r4b_evaluate import rank_diagnostics,scene_resamples
from r9_validate_cpu import weighted_metrics
from e05_competition_eval import CLASSES

OUT=Path('runs/val/mmd-r20-cross-review')
CLA=Path('runs/val/mmd-r20-claude');COD=Path('runs/val/mmd-r20-codex')
KEYS=P.KEYS

def save(n,v):R.save(OUT/n,v)
def pred(root,n):return R.unpack(R.read(root/'predictions'/(n+'.json.gz')))
def metric(truth,rows):return P.score_metrics(R,truth,rows)

def run():
    t=time.monotonic();OUT.mkdir(parents=True,exist_ok=True)
    manifest=R.read(CLA/'manifest.json');checked=[]
    for path,v in manifest.items():
        p=Path(path);assert R.sha(p)==v['sha256'] and p.stat().st_size==v['bytes'],path
        checked.append(path)
    cl=R.read(CLA/'ledger.json');co=R.read(COD/'ledger.json')
    plans={}
    for tag in ['e1','e2','e3','e4']:plans.update(R.read(CLA/(tag+'_plan.json')))
    assert set(plans)==set(cl) and len(cl)==84
    assert all(plans[n]==v['config'] for n,v in cl.items())
    assert cl['B']['config']=={'Y':3.5,'w':{'R':2,'D':2,'F':4,'V':4}}
    assert cl['B']['total_weight']==15.5
    assert pred(CLA,'B')==pred(CLA,'add_V4')
    assert pred(CLA,'addBest_W4')==pred(CLA,'B_Vbest_instead')
    assert pred(CLA,'add_V2')==pred(COD,'final_V09_add_candidate')
    for n,v in co.items():assert R.sha(v['prediction_path'])==v['prediction_sha256']
    d=R.load(members=False);stems=d['stems'];truth=d['truth'];dims=d['dims']
    scene=R.read(d['index']['h600']['scene_groups']['path'])['scene_groups']
    blocks=defaultdict(list)
    for i,s in enumerate(stems):blocks[scene[s]].append(i)
    groups=sorted(blocks)
    count=np.zeros((12,len(stems)),int)
    for i,s in enumerate(stems):
        for b in truth[s]:count[b.category,i]+=1
    rare=[i for i in range(12) if len({scene[s] for s in stems if any(b.category==i for b in truth[s])})<20]
    tri_scenes=sorted({scene[s] for s in stems if any(b.category==11 for b in truth[s])})
    omit_scenes=sorted(set(sorted(groups,key=lambda g:(-len(blocks[g]),g))[:8]) | {scene[s] for s in stems if any(b.category in rare for b in truth[s])})
    identity=np.ones(len(stems),int)
    draws=scene_resamples([blocks[g] for g in groups],len(stems),300)
    slices={}
    for g in omit_scenes:
        w=identity.copy();w[blocks[g]]=0;slices['omit:'+g]=w
    w=identity.copy()
    for g in tri_scenes:w[blocks[g]]=0
    slices['omit_all_tricycle_scenes']=w
    order=sorted(blocks);perm=np.random.default_rng(20261130).permutation(len(order))
    fold_of=np.empty(len(stems),int)
    for k,gi in enumerate(perm):fold_of[blocks[order[gi]]]=k%5
    for f in range(5):slices['fold'+str(f)]=(fold_of==f).astype(int)
    novel=set(R.read(d['index']['h600']['scene_slices']['path'])['novel'])
    slices['novel']=np.array([s in novel for s in stems],int);slices['shared']=1-slices['novel']
    weights=[identity,*draws,*slices.values()]
    banks={'V09':pred(COD,'V09'),'Final_W2':pred(COD,'final_V09_add_candidate'),'Final_W4':pred(CLA,'B'),'Best_W4':pred(CLA,'addBest_W4')}
    tables={};no_tri={};no_rare={};scores={};rankings={}
    refs={'V09':co['V09']['metrics'],'Final_W2':co['final_V09_add_candidate']['metrics'],'Final_W4':cl['B']['metrics'],'Best_W4':cl['addBest_W4']['metrics']}
    for n,bank in banks.items():
        assert list(bank)==stems
        scores[n]=metric(truth,bank)
        assert max(abs(scores[n][k]-refs[n][k]) for k in KEYS)<1e-12
        if n in ['Final_W4','Best_W4']:
            oldpc=cl['B' if n=='Final_W4' else 'addBest_W4']['per_class']
            assert all(abs(scores[n]['per_class'][c]['AP50-95']-oldpc[c])<1e-12 for c in CLASSES)
        rank,counts,_=rank_diagnostics(truth,bank,dims);rankings[n]=(rank,counts)
        tables[n]=weighted_metrics(rank,counts,weights)
        assert max(abs(tables[n][0,i]-scores[n][k]) for i,k in enumerate(KEYS))<1e-12
        ct=counts.copy();ct[11]=0
        no_tri[n]=weighted_metrics({k:v for k,v in rank.items() if k!=11},ct,weights)*12/11
        ct=counts.copy();ct[rare]=0
        no_rare[n]=weighted_metrics({k:v for k,v in rank.items() if k not in rare},ct,[identity,*draws])*12/(12-len(rare))
        print('paired input verified',n,flush=True)
    def delta_summary(a,b,tab):
        v=100*(tab[a]-tab[b])
        return {'point_pp':dict(zip(KEYS,v[0])),'ci95_pp':dict(zip(KEYS,np.quantile(v[1:301],[.025,.975],axis=0).T)),
                'positive_fraction':dict(zip(KEYS,(v[1:301]>0).mean(0))),
                'slices':{label:dict(zip(KEYS,v[301+j])) for j,label in enumerate(slices) if len(v)>301}}
    pairs={}
    for a,b in [('Final_W2','V09'),('Final_W4','V09'),('Best_W4','V09'),('Final_W4','Final_W2'),('Best_W4','Final_W4')]:
        pairs[a+'--'+b]={'all12':delta_summary(a,b,tables),'without_tricycle':delta_summary(a,b,no_tri),'without_rare_classes':delta_summary(a,b,no_rare)}
    save('direct_pairs.json',{'scores':scores,'pairs':pairs,'scene_count':len(groups),'draws':300,'seed':20261124,'rare_classes':[CLASSES[i] for i in rare],
         'omitted_scenes':omit_scenes,'tricycle_scenes':tri_scenes,'fold_by_stem':dict(zip(stems,fold_of)),
         'class_absent_draws':{c:int(sum((count@w)[i]==0 for w in draws)) for i,c in enumerate(CLASSES)},
         'inputs':{n:{'sha256':R.sha(root/'predictions'/(key+'.json.gz')),'path':str(root/'predictions'/(key+'.json.gz'))} for n,root,key in [('V09',COD,'V09'),('Final_W2',COD,'final_V09_add_candidate'),('Final_W4',CLA,'B'),('Best_W4',CLA,'addBest_W4')]}})
    # Audit Final-only selector from the existing 43 predictions; do not run fusion.
    nf=R.read(CLA/'nested_final_only.json');pool=[]
    for n,v in cl.items():
        c=v['config'];ww=c['w']
        if c.get('Y',0)>0 and c.get('conf_type','avg')=='avg' and len(ww)>=3 and 'V' in ww and not set(ww)&set('WLM') and not n.startswith('single'):pool.append(n)
    assert pool==nf['pool'] and len(pool)==43
    masks=[]
    for k in range(5):masks.extend([(fold_of!=k).astype(int),(fold_of==k).astype(int)])
    base=weighted_metrics(*rankings['V09'],masks)[:,0]
    selection={};oof={};selection_scores={}
    for n in pool:
        rank,counts,_=rank_diagnostics(truth,pred(CLA,n),dims)
        selection_scores[n]=weighted_metrics(rank,counts,masks)[:,0]
    fold_results=[]
    for k in range(5):
        best=max(pool,key=lambda n:selection_scores[n][2*k]);expected=nf['folds'][k]
        assert best==expected['selected'] and expected['images']==int((fold_of==k).sum())
        train=100*(selection_scores[best][2*k]-base[2*k]);test=100*(selection_scores[best][2*k+1]-base[2*k+1])
        assert abs(train-expected['in_sample_delta_pp'])<1e-10 and abs(test-expected['test_delta_pp'])<1e-10
        chosen=pred(CLA,best)
        for i,s in enumerate(stems):
            if fold_of[i]==k:oof[s]=chosen[s]
        fold_results.append({'fold':k,'selected':best,'train_delta_pp':train,'test_delta_pp':test,'images':expected['images']})
    assert set(oof)==set(stems) and all(len({int(fold_of[i]) for i in blocks[g]})==1 for g in groups)
    historical=metric(truth,oof);canonical=metric(truth,{s:oof[s] for s in stems})
    assert max(abs(historical[k]-nf['pooled_oof'][k]) for k in KEYS)<1e-12
    R.cache(OUT/'nested_final_oof.json.gz',{s:oof[s] for s in stems})
    save('nested_audit.json',{'pool_matches':True,'scene_disjoint':True,'folds':fold_results,'original_order_metrics':historical,'canonical_metrics':canonical,
         'canonical_delta_pp':100*(canonical['mAP50-95']-scores['V09']['mAP50-95']),
         'canonical_minus_original_pp':{k:100*(canonical[k]-historical[k]) for k in KEYS},'selection_scores':selection_scores,
         'limitations':'Pool designed adaptively using H600; outer validation remains historically reused. No inner CV. Checkpoint Best selection is not nested by these folds.'})
    geom=R.read(CLA/'geom.json');geos={}
    for n in ['g1','g3','g10','pin']:
        sc=metric(truth,pred(CLA,'geom_'+n));assert max(abs(sc[k]-geom[n][k]) for k in KEYS)<1e-12
        geos[n]=sc
    save('audit.json',{'manifest_files':len(checked),'manifest_all_passed':True,'plans_match_ledger':True,'ledger_count':len(cl),'codex_ledger_hashes_passed':True,
         'W2_cross_agent_box_parity':True,'B_addV4_parity':True,'BestW4_duplicate_parity':True,'geometry_scores':geos,
         'new_source':str(Path(__file__)),'source_sha256':R.sha(__file__),'exit_code':0,'wall_seconds':time.monotonic()-t,
         'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'device':'cpu','threads':1})
    print('review complete',flush=True)

if __name__=='__main__':run()
