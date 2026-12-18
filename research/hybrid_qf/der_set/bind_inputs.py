"""Immutable B700 B243+457 manifest and lineage, before annotations enter a head."""
import gzip
import hashlib
import json
import os
from collections import Counter,defaultdict
from pathlib import Path
import sys,time
import numpy as np
import torch

ROOT=Path.cwd().resolve()
RR=ROOT/'runs/research'
AOLD=RR/'hybrid-qf-a-b700-oof-20261218a'
NRF=RR/'nrf-20261217a'
DR=RR/'hybrid-qf-a-dr457-prep-20261218a'
FEATURES=RR/'c3r-20261214a/quality/B.npz'
SOURCES='DER'
SEED='HybridQA-B700-OOF-v1:'
PINS={
 'runs/research/c3r-20261214a/B.json':'3a5e334c61ebf374c2dd00e3213503171b71564f71c5ac66ea538074ce12a34a',
 'runs/research/c3r-20261214a/quality/B.npz':'eecc91548bf5789215521b4c3ba2c89df5eb9fd71777c62fe58d36bab3bfc7d3',
 'runs/research/r19-lf-e0-20261215a/inputs/B.json':'75abddeb667e48ec0f2065b59aae091b17f530c2e5cbe535092d7d3c433f0ddc',
 'runs/research/r20-lgf-20261215a/D/B.json.gz':'51e15e9dd2259de5e5b1b3ad8bacc86d9e7fd43e44a0dd38436a89a252db9cb0',
 'runs/research/r20-lgf-20261215a/R/B.json.gz':'a302bed6aabf1ddbc8f37e049430acd7bcfe398435ab6129f07fc2177f4c84c7',
 'runs/val/mmd-r4a-scene-reviewed.json':'2f81b0167c74afae5fb2ae193dafdd32b49ffa26d9dcd754158fdb5207e9deb2',
 'runs/research/hybrid-qf-a-20261218a/src/stage_a.py':'32ec0e2ccb494355b3fd31c5b394e1d4f73717ea1e66fdffe8957071666f29bc',
 'runs/research/astra-dense1400-20261217a/ecdet_adapter.py':'3f9b4b2bdaecb624041c4bdaae47bd84720e56397d80d6cc49cf31f17c9fa3a7',
 'e05_competition_eval.py':'22e1ed8895aa9081875fd4385369caa3cf64fad89a6a3bbbd102f1f57ce728a2',
}
W={'D':'00659103c74f26b7fcf16f10e2eb4400d18f80350c67ce6c5664a345d13866a6',
   'E':'4d6a247891b5fdbb8d9916d27ef0c31b3bbe1e0b75b3602d25ef62cd5f495748',
   'R':'debae63b7ca21c4446818547ad22c0ec1416c63d9d2eefeb9bb5d59d4bdc43e0'}
OLD={'D':'b4c0d2248004e2d2283fe173f4ae51f9c5c5e49850468a0b70a2203c81aaed49',
     'E':'8473fcd6644f51fdf7fe3a28cf988d7a99e8acd19429ee0a1282b7365e36b9f3',
     'R':'2fe6fe1e26837c173bf11fe2e230bf211cbe3b835218aef07a5c011d6db169ab'}

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def read(p):
    p=Path(p)
    with (gzip.open if p.suffix=='.gz' else open)(p,'rt') as f:return json.load(f)

def freeze_write(p,obj):
    p=Path(p);s=p.with_suffix('.part')
    if p.exists():raise FileExistsError(p)
    with s.open('x') as f:json.dump(obj,f,indent=2,allow_nan=False);f.write('\n')
    s.rename(p)

def check(ver,path):
    if sha(path)!=ver:raise ValueError('sealed input differs: '+str(path))

def ingest(part):
    t=time.monotonic();c=time.process_time()
    for p,h in PINS.items():check(h,ROOT/p)
    annotations=read(ROOT/next(iter(PINS)))
    meta={Path(x['file_name']).stem:x for x in annotations['images']}
    stems=list(meta)
    assert len(stems)==700 and sorted(x['id'] for x in annotations['categories'])==list(range(12))
    groups=read(ROOT/'runs/val/mmd-r4a-scene-reviewed.json')['scene_groups']
    grp=defaultdict(list)
    for s in stems:grp[groups[s]].append(s)
    assert len(grp)==290
    fold={}
    sizes=[0]*5
    for g in sorted(grp,key=lambda g:hashlib.sha256((SEED+g).encode()).digest()):
        i=min(range(5),key=lambda j:(sizes[j],j));sizes[i]+=len(grp[g])
        fold.update({s:i for s in grp[g]})
    assert sizes==[139,137,136,136,152]

    banks={}
    for k,h in OLD.items():
        p=NRF/('features-'+k+'B.pt')
        check(h,p)
        receipt=next(json.loads(s) for s in (NRF/('export-'+k+'B.log')).read_text().splitlines() if s.startswith('{"kind"'))
        assert receipt['weights']==W[k] and receipt['sha256']==h and receipt['images']==243 and receipt['dims']==256
        banks[k]=torch.load(p,map_location='cpu',mmap=True,weights_only=True)
    common=set(banks['D'])
    assert len(common)==243 and all(x.keys()==common for x in banks.values())
    rest=set(stems)-common
    assert len(rest)==457 and len({groups[s] for s in rest})==127 and not {groups[s] for s in rest}&{groups[s] for s in common}
    new={}
    if part=='full':
        final=read(DR/'complete.json')
        if final.get('outcome')!='COMPLETE' or final.get('exit_code')!=0:
            raise ValueError('DR457 has not completed both certified halves')
        cohort=hashlib.sha256('\n'.join(f'{k}:{meta[k]["id"]}' for k in sorted(rest)).encode()).hexdigest()
        assert cohort=='1a34221b9a6d46f6be8a3d21a36deecb10f3cd5a6223324b092917907b3d3727'
        for k in ('D','R'):
            check('fb1784bcad383789fa190e5774bcfda89232d7d12fce75c91adf1a3c064556f5',NRF/'src/extract.py')
            meta_d=read(DR/'prep.json')
            assert meta_d['inherited_exporter']=='fb1784bcad383789fa190e5774bcfda89232d7d12fce75c91adf1a3c064556f5' and meta_d['cohort_sha']==cohort
            check(meta_d['source_sha'],DR/'dr457.py')
            assert meta_d['old_banks_sha'][k]==OLD[k] and meta_d['weights'][k]==W[k]
            receipt=read(DR/('export-'+k+'.json'))
            assert receipt['cohort']==cohort and receipt['kind']==k and receipt['images']==457 and receipt['weights']==W[k]
            p=DR/('features-'+k+'B457.pt')
            check(receipt['sha'],p)
            x=torch.load(p,map_location='cpu',mmap=True,weights_only=True)
            assert x.keys()==rest
            banks[k].update(x)
            new[k]=receipt['sha']

    rawfiles={'D':'r20-lgf-20261215a/D/B.json.gz','E':'r19-lf-e0-20261215a/inputs/B.json','R':'r20-lgf-20261215a/R/B.json.gz'}
    raw={k:read(RR/v) for k,v in rawfiles.items()};raw['E']=raw['E']['rows']
    assert all(x.keys()==meta.keys() for x in raw.values())
    # Preserve the exact E raw order validated by original Hybrid A; the
    # row-by-row fingerprint, not an assumed sort by COCO IDs, certifies it.
    stems=list(raw['E'])
    with np.load(FEATURES,allow_pickle=False) as z:
        S=z['S'].reshape(700,100,25);V=z['V'].reshape(700,100,256)
    return dict(stems=stems,meta=meta,raw=raw,fg=groups,fold=fold,sizes=sizes,banks=banks,
                E_summary=S,E_feature=V,old_cohort=common,new_bank_sha=new,
                seconds=dict(wall=time.monotonic()-t,cpu=time.process_time()-c))

def weight_sources():
    sys.path[:0]=[str(RR/'hybrid-qf-a-20261218a/src'),str(RR/'astra-dense1400-20261217a'),str(ROOT)]
    sys.path.append(str(ROOT/'runs/ops/r45-production-20261207/prodenv/lib/python3.10/site-packages'))
    from ecdet_adapter import nms_top100
    # Retain the exact existing complete raw WBF .75 pipeline, not model Top100.
    from stage_a import fromrow,nms,fuse,asrows,valid_box
    def ref(all_rows):
        banks=[nms([fromrow(r) for r in x],.70) for x in all_rows]
        return asrows(sorted((b for b in nms(fuse(banks,.75,[1,1,1]),.70)
                   if b.confidence>=.001 and valid_box(b)),key=lambda b:-b.confidence)[:100])
    return nms_top100,ref

def backmap(cap):
    rows=cap['rows'];q=cap['query_id'];x=cap['native_feature']
    assert rows.dtype==torch.float64 and rows.shape==(len(q),6) and x.shape==(len(q),256)
    assert q.dtype==torch.long and bool(((q>=0)&(q<900)).all()) and bool(torch.isfinite(x).all())
    a=rows.numpy()
    assert len(set((int(j),int(r[0])) for r,j in zip(a,q.tolist())))==len(q)
    many=defaultdict(list)
    for i,r in enumerate(a):many[tuple(r)].append(i)
    return many,q.numpy(),x.float().numpy()

def bind(dataset,part,out=None,*,coherent=True):
    t=time.monotonic();c=time.process_time()
    top,ref=weight_sources()
    names=[s for s in dataset['stems'] if part=='full' or s in dataset['old_cohort']]
    stats={k:Counter() for k in SOURCES}
    audits=[]; packs=[]; refs=[]; perms=[];sup=0
    for st,stem in enumerate(dataset['stems']):
        if stem not in names:continue
        img=dataset['meta'][stem]
        row_banks=[dataset['raw'][k][stem] for k in SOURCES]
        arr=np.zeros((300,6),dtype=np.float64)
        features=np.zeros((300,256),dtype=np.float32)
        ids=np.full((300,2),-1,dtype=np.int64)
        valid=np.zeros(300,bool);seen=valid.copy()
        sources=np.repeat(np.arange(3),100)
        echeck,n=[],0
        cohort='B243' if stem in dataset['old_cohort'] else 'B457'
        for family,source_rows in zip(SOURCES,row_banks):
            si=SOURCES.index(family)*100
            baseline_raw=source_rows
            cap=dataset['banks'][family].get(stem)
            if family=='D' and coherent:
                assert cap is not None
                # A distinct internally aligned set of D hypotheses. Never
                # transfer its row ids/hidden to a WBF reference candidate.
                source_rows=cap['rows'].tolist()
            kept=top([r for r in source_rows if r[5]>=.001],torch)
            assert 0<len(kept)<=100
            z=np.asarray(kept,dtype=np.float64)
            idcs={id(r):i for i,r in enumerate(source_rows)}
            valid[si:si+len(z)]=True;arr[si:si+len(z)]=z
            ids[si:si+len(z),0]=[idcs[id(x)] for x in kept]
            if cap is not None:
                b,q,x=backmap(cap)
            if family=='D' and coherent:
                old_top=top([r for r in baseline_raw if r[5]>=.001],torch)
                stats[family][cohort+':exact_old_WBF_top100_overlap']+=sum(tuple(t) in b for t in old_top)
            if family=='E':
                summary=np.c_[np.eye(12)[z[:,0].astype(int)],np.log(z[:,3:5]*[img['width'],img['height']]),
                              np.full(len(z),img['width']),z[:,5]].astype('f')
                assert len(z)==100 and np.array_equal(summary,dataset['E_summary'][st,:,:16])
                assert len(np.unique(summary,axis=0))==100
                features[si:si+100]=dataset['E_feature'][st]
                assert np.isfinite(features[si:si+100]).all()
                # This is a historical exact raw identity + producer-row proof,
                # not a claim that E B457 numeric decoder indices were stored.
                seen[si:si+100]=True
            for j,r in enumerate(z):
                p=si+j
                match=[] if cap is None else b.get(tuple(r),[])
                if len(match)==1:
                    qix=match[0];ids[p,1]=q[qix]
                    if family=='E':
                        echeck.append(bool(np.array_equal(x[qix],features[p])))
                    else:
                        features[p]=x[qix];seen[p]=True
                elif cap is not None:
                    if family=='D' and coherent:raise ValueError('duplicate exact D candidate under its own producer')
                    stats[family][cohort+':ambiguous' if match else cohort+':missing']+=1
            if family=='E' and cap is not None:
                stats[family]['B243:crosscheck_equal']+=sum(echeck)
                stats[family]['B243:crosscheck_rows']+=len(echeck)
            stats[family][cohort+':native_top100']+=len(z)
            stats[family][cohort+':certified']+=int(seen[si:si+100].sum())
        assert bool((~seen|valid).all())
        support=all(bool(seen[sources==i].any()) for i in range(3))
        sup+=support
        # Precompute frozen deterministic within-frame/family/class/score-band rotation.
        # Same groups, ordering and band boundary as setfusion.feature_arm.
        bins=np.searchsorted(np.array([.05,.20,.50],np.float32),arr[:,5].astype('f'),side='right')
        code=(sources*12+arr[:,0].astype(np.int64))*4+bins
        perm=np.arange(300,dtype=np.int64)
        for co in np.unique(code[seen]):
            m=np.flatnonzero(seen&(co==code))
            if len(m)>1:perm[m]=np.roll(m,1)
        perms.append(int((perm!=np.arange(300)).sum()))
        if out is not None:
            packs.append((arr,features,valid,seen,ids,perm))
            refs.append(ref(row_banks))
        audits.append((stem,support))
    receipt=dict(images=len(audits),scenes=len({dataset['fg'][s] for s,_ in audits}),fold_images=dataset['sizes'],support_images=int(sup),
        support_scenes=len({dataset['fg'][s] for s,ok in audits if ok}),
        learned_D_seed_contract=('NRF-native-row-query' if coherent else 'audit_historical_R20_geometries'),lineage={k:dict(c) for k,c in stats.items()},
        fold_support=[sum(ok and dataset['fold'][s]==f for s,ok in audits) for f in range(5)],permuted=sum(perms),new_bank_sha=dataset['new_bank_sha'],
        seconds=dict(wall=time.monotonic()-t,cpu=time.process_time()-c))
    if out is not None:
        rows,x,valid,seen,ids,perm=zip(*packs)
        arrays=(np.stack(rows),np.stack(x),np.stack(valid),np.stack(seen),np.stack(ids),np.stack(perm))
        data=dict(stems=np.array(names),rows=arrays[0],features=arrays[1],valid=arrays[2],seen=arrays[3],
                  lineage=arrays[4],perm=arrays[5],fold=np.array([dataset['fold'][s] for s in names]))
        path=out/'fit_bank.npz'
        with path.open('xb') as f:np.savez(f,**data)
        freeze_write(out/'reference.json',dict(zip(names,refs)))
        receipt.update(bank_sha=sha(path),reference_sha=sha(out/'reference.json'))
    return receipt

if __name__=='__main__':
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    p=sys.argv[1]
    assert p in ('B243','full','historical-D-audit')
    part='B243' if p=='historical-D-audit' else p
    d=ingest(part);res=bind(d,part,None if len(sys.argv)!=3 else Path(sys.argv[2]),coherent=(p!='historical-D-audit'))
    if len(sys.argv)==3:freeze_write(Path(sys.argv[2])/'bind.json',res)
    res['ingest']=d['seconds']
    print(json.dumps(res),flush=True)
