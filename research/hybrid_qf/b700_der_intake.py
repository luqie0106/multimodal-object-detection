"""Certificate and lightweight row-index bank only. Never reads GT for scoring."""
import argparse
import collections
import gzip
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

B='runs/research/c3r-20261214a/B.json'
SC='runs/val/mmd-r4a-scene-reviewed.json'
E_RAW='runs/research/r19-lf-e0-20261215a/inputs/B.json'
E_VER='runs/research/c3r-20261214a/quality/B.npz'
D_RAW='runs/research/r20-lgf-20261215a/D/B.json.gz'
R_RAW='runs/research/r20-lgf-20261215a/R/B.json.gz'
DR='runs/research/hybrid-qf-a-dr457-prep-20261218a'
NRF='runs/research/nrf-20261217a'
SOURCES=('D','E','R')
PINS={
 B:'3a5e334c61ebf374c2dd00e3213503171b71564f71c5ac66ea538074ce12a34a',
 SC:'2f81b0167c74afae5fb2ae193dafdd32b49ffa26d9dcd754158fdb5207e9deb2',
 E_RAW:'75abddeb667e48ec0f2065b59aae091b17f530c2e5cbe535092d7d3c433f0ddc',
 E_VER:'eecc91548bf5789215521b4c3ba2c89df5eb9fd71777c62fe58d36bab3bfc7d3',
 D_RAW:'51e15e9dd2259de5e5b1b3ad8bacc86d9e7fd43e44a0dd38436a89a252db9cb0',
 R_RAW:'a302bed6aabf1ddbc8f37e049430acd7bcfe398435ab6129f07fc2177f4c84c7',
 NRF+'/features-DB.pt':'b4c0d2248004e2d2283fe173f4ae51f9c5c5e49850468a0b70a2203c81aaed49',
 NRF+'/features-RB.pt':'2fe6fe1e26837c173bf11fe2e230bf211cbe3b835218aef07a5c011d6db169ab'}
WEIGHTS={
 'D':'00659103c74f26b7fcf16f10e2eb4400d18f80350c67ce6c5664a345d13866a6',
 'R':'debae63b7ca21c4446818547ad22c0ec1416c63d9d2eefeb9bb5d59d4bdc43e0'}
DR_SEAL='78208dff78e0d373a6c9e47f36e40208dc217a24f5d991ec85f709e8aa77c723'
COHORT='1a34221b9a6d46f6be8a3d21a36deecb10f3cd5a6223324b092917907b3d3727'
SEED='HybridQA-B700-OOF-v1:'


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else _sha_310(f)


def _sha_310(f):
    h=hashlib.sha256()
    for data in iter(lambda:f.read(2<<20),b''):
        h.update(data)
    return h.hexdigest()


def read(p):
    p=Path(p)
    with (gzip.open if p.suffix=='.gz' else open)(p,'rt') as f:
        return json.load(f)


def key(row):
    return (int(row[0]),*(float(a) for a in row[1:]))


def unique_bank(rows):
    unique={}
    repeated=set()
    for i,r in enumerate(rows):
        k=key(r)
        if k in unique:
            repeated.add(k)
        else:
            unique[k]=i
    return unique,repeated


def check_dr():
    p=Path(DR)
    x=read(p/'complete.json')
    if x['outcome']!='COMPLETE' or x['exit_code']!=0 or x['seal']!=DR_SEAL:
        raise ValueError('DR457 both-source certified completion absent')
    if x['gpu_lock_upper_s']>360 or x['wall_s']>600 or x['cpu_core_s']>360:
        raise ValueError('DR457 resource envelope failed')
    out={}
    for k,h in WEIGHTS.items():
        v=read(p/f'export-{k}.json')
        f=p/f'features-{k}B457.pt'
        if v!=x['certified_exports'][k] or (v['kind'],v['cohort'],v['weights'],v['images'])!=(k,COHORT,h,457):
            raise ValueError(f'{k} export seal mismatch')
        if sha(f)!=v['sha']:
            raise ValueError(f'{k} export changed')
        out[k]=v['sha']
    return out


def main(folder):
    started=time.monotonic()
    c0=time.process_time()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise ValueError('CPU only')
    resource.setrlimit(resource.RLIMIT_CPU,(45,48))
    cert=check_dr()
    sys.path.insert(0,'runs/research/astra-dense1400-20261217a')
    import numpy as np
    import torch
    from ecdet_adapter import nms_top100
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    for p,v in PINS.items():
        if sha(p)!=v:
            raise ValueError('sealed input changed: '+p)
    metadata={Path(r['file_name']).stem:r for r in read(B)['images']}
    scene=read(SC)['scene_groups']
    raw=dict(D=read(D_RAW),E=read(E_RAW)['rows'],R=read(R_RAW))
    ids=list(raw['E'])
    cohort=set(ids)
    if len(cohort)!=700 or cohort!=metadata.keys() or any(x.keys()!=cohort for x in raw.values()):
        raise ValueError('not exact official B700 raw scope')
    ht={}
    sets=[]
    for k in 'DR':
        here=[torch.load(f,map_location='cpu',mmap=True,weights_only=True) for f in
              (f'{NRF}/features-{k}B.pt',f'{DR}/features-{k}B457.pt')]
        old,new=list(map(set,here))
        if len(old)!=243 or len(new)!=457 or old&new or old|new!=cohort:
            raise ValueError(f'partition changed for {k}')
        sets.append((old,new))
        ht[k]=here
    if sets[0]!=sets[1]:
        raise ValueError('D/R old/new partitions differ')
    old,new=sets[0]
    h=hashlib.sha256('\n'.join(f'{i}:{metadata[i]["id"]}' for i in sorted(new)).encode()).hexdigest()
    if h!=COHORT:
        raise ValueError('B457 approved cohort changed')
    with np.load(E_VER,allow_pickle=False) as e:
        es=e['S']
        if es.shape!=(70000,25):
            raise ValueError('expected E real summary contract')
        # Inspect only header and keep V on disk. E V is gathered by these indices later.
        with e.zip.open('V.npy') as v:
            ver=np.lib.format.read_magic(v)
            shape,_,e_dtype=np.lib.format._read_array_header(v,ver)
        if shape!=(70000,256) or e_dtype.kind!='f':
            raise ValueError('expected E true visual data shape')
    raw_index=np.full((700,3,100),-1,dtype=np.int16)
    feat_index=np.full((700,3,100),-1,dtype=np.int32)
    native_qid=np.full((700,3,100),-1,dtype=np.int16)
    where=np.array([int(i in new) for i in ids],dtype=np.uint8)
    cats=np.full((700,3,100),-1,dtype=np.int8)
    stats={k:{c:collections.Counter() for c in ('B243','B457')} for k in SOURCES}
    for i,stem in enumerate(ids):
        part=int(stem in new)
        subset='B457' if part else 'B243'
        for j,k in enumerate(SOURCES):
            r=raw[k][stem]
            keep=nms_top100([x for x in r if x[5]>=.001],torch)
            by_id={id(x):m for m,x in enumerate(r)}
            tally=stats[k][subset]
            tally['images']+=1
            tally['raw']+=len(r)
            tally['nms_top100']+=len(keep)
            good=0
            if k=='E':
                img=metadata[stem]
                box=np.asarray(keep)
                fingerprint=np.column_stack((np.eye(12)[box[:,0].astype(int)],np.log(box[:,3:5]*[img['width'],img['height']]),
                                             np.full(len(box),img['width']),box[:,5])).astype('f')
                if (len(keep)!=100 or not np.array_equal(es[100*i:100*(i+1),:16],fingerprint) or
                    len(np.unique(fingerprint,axis=0))!=100):
                    raise ValueError('E exact fingerprint failed '+stem)
                for z,row in enumerate(keep):
                    raw_index[i,j,z]=by_id[id(row)]
                    feat_index[i,j,z]=100*i+z
                    cats[i,j,z]=int(row[0])
                good=len(keep)
            else:
                old_frame=ht[k][part][stem]
                hist=old_frame['rows'].tolist()
                q=old_frame['query_id']
                vf=old_frame['native_feature']
                if (q.shape!=(len(hist),) or vf.shape!=(len(hist),256) or q.min()<0 or q.max()>=300):
                    raise ValueError('invalid native query lineage '+stem+' '+k)
                if torch.unique(12*q+old_frame['rows'][:,0].long()).numel()!=len(hist):
                    raise ValueError('ambiguous same query/class lineage '+stem+' '+k)
                m,dupe=unique_bank(hist)
                _,raw_dupe=unique_bank(r)
                for z,row in enumerate(keep):
                    raw_index[i,j,z]=by_id[id(row)]
                    cats[i,j,z]=int(row[0])
                    key0=key(row)
                    if key0 in dupe or key0 in raw_dupe:
                        tally['nonunique']+=1
                    elif key0 not in m:
                        tally['unmatched']+=1
                    else:
                        p=m[key0]
                        if not torch.isfinite(vf[p]).all():
                            tally['nonfinite_visual']+=1
                        else:
                            feat_index[i,j,z]=p
                            native_qid[i,j,z]=int(q[p])
                            good+=1
            tally['exact']+=good
            tally['full_images']+=int(good==len(keep))
    bank=np.count_nonzero(feat_index>=0,axis=2)
    all_three=(bank>0).all(1)
    at_least_four=(bank>=4).all(1)
    groups=collections.defaultdict(list)
    for i,stem in enumerate(ids):
        groups[scene[stem]].append(i)
    sizes=[0]*5
    assigned=np.zeros(700,dtype=np.uint8)
    for g in sorted(groups,key=lambda g:hashlib.sha256((SEED+g).encode()).digest()):
        i=min(range(5),key=lambda j:(sizes[j],j))
        assigned[groups[g]]=i
        sizes[i]+=len(groups[g])
    if sizes!=[139,137,136,136,152] or len(groups)!=290:
        raise ValueError('frozen folds changed')
    common=lambda ok:{'images':int(ok.sum()),'scenes':len({scene[ids[i]] for i in np.flatnonzero(ok)}),
                    'by_fold':[int((ok&(assigned==i)).sum()) for i in range(5)]}
    folder.mkdir(parents=True,exist_ok=False)
    with (folder/'index.tmp').open('xb') as f:
        np.savez_compressed(f,stems=np.array(ids),source=np.array(SOURCES),raw_index=raw_index,
                            feature_row=feat_index,native_query_id=native_qid,detector_class=cats,
                            is_dr457=where,fold=assigned)
        f.flush();os.fsync(f.fileno())
    (folder/'index.tmp').rename(folder/'index.npz')
    receipt=dict(outcome='COVERAGE_ONLY',scope='B700 existing official metadata and sealed caches; no GT evaluation',
                 dr=cert,known_assets=PINS,dims=256,images=700,scenes=290,fold_images=sizes,
                 by_family=stats,at_least_one_each=common(all_three),at_least_four_each=common(at_least_four),
                 e_dtype=str(e_dtype),e_identity='unique exact C3-R fingerprint; native query id was not serialized',
                 pad=-1,index_sha=sha(folder/'index.npz'),index_bytes=(folder/'index.npz').stat().st_size,
                 seconds={'cpu':time.process_time()-c0,'wall':time.monotonic()-started},gpu_s=0,
                 evaluation_started=False,scope_note='Nonunique/missing are masked not imputed. Support is before action construction, NOT actual paired coverage.')
    tmp=folder/'coverage.tmp'
    with tmp.open('x') as f:
        json.dump(receipt,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    tmp.rename(folder/'coverage.json')
    print((folder/'coverage.json').read_text(),end='')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    main(p.parse_args().out)
