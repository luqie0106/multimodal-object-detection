"""Final CPU-only R29-B OOF/output integrity audit; summary export, no new fitting/search."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='2'
from pathlib import Path
import zipfile
import numpy as np
import joblib
from threadpoolctl import threadpool_limits
from r24_data import read,save,sha,unpack
from r29_astra_core import box


def main():
    cfg=read('r29_astra_b_protocol.json');out=Path(cfg['output']);src=Path(cfg['r29']);sup=Path(cfg['supplement'])
    meta=read(out/'prepared.json');stems=meta['stems'];data=dict(np.load(out/'prepared.npz'))
    assert sha(src/'evaluation.json')==meta['hashes']['original']
    assert sha(src/'inference/index.json')==meta['hashes']['index']
    assert sha(src/'predictions/V10.json.gz')==meta['hashes']['V10']
    assert sha(sup/'pretop/Local-A.json.gz')==meta['hashes']['local_A']
    assert sha('r29_astra_b_protocol.json')==meta['hashes']['protocol']
    stats=read(out/'statistics.json');base=unpack(read(src/'predictions/V10.json.gz'))
    learning=read(out/'learning.json');preds=dict(np.load(out/'learning_predictions.npz'));donors=dict(np.load(out/'shuffle_donors.npz'))
    assert learning['config_sha256']==sha('r29_astra_b_learning.json')
    common=np.c_[data['G'],data['L'][:,[0,1,3,4,5,6]]];extra=data['L'][:,[2,*range(7,24)]]
    eligible=preds['eligible'];nulls={};models=[]
    for f in range(5):
        tr=np.flatnonzero(eligible&(data['fold']!=f));te=np.flatnonzero(eligible&(data['fold']==f))
        assert {meta['scenes'][stems[i//100]] for i in tr}.isdisjoint({meta['scenes'][stems[i//100]] for i in te})
        for part,ids in [('train',tr),('test',te)]:
            donor=donors[f'{part}_{f}'];assert np.array_equal(ids,donors[f'{part}_ids_{f}'])
            good=donor>=0;assert set(donor[good]).issubset(set(ids))
            assert np.array_equal(data['G'][ids[good],2],data['G'][donor[good],2])
            assert all(meta['scenes'][stems[a//100]]!=meta['scenes'][stems[b//100]] for a,b in zip(ids[good],donor[good]))
            nulls[f'{part}_{f}']=int((~good).sum())
        for mode in ['Global','Local','Shuffle']:
            p=out/'models'/f'{mode}-fold{f}.joblib';model=joblib.load(p)
            if mode=='Global':x=common[te]
            elif mode=='Local':x=np.c_[common[te],extra[te]]
            else:
                dd=donors[f'test_{f}'];e=extra[np.maximum(dd,0)].copy();e[dd<0]=0;x=np.c_[common[te],e]
            assert np.array_equal(model.predict(x),preds[mode][te]),(mode,f)
            models.append(dict(path=str(p),sha256=sha(p)))
    action_diagnostics={}
    for mode in ['Global','Local','Shuffle']:
        name='Learn-'+mode;pred=unpack(read(out/'predictions'/f'{name}.json.gz'))
        use=eligible&(preds[mode]>read('r29_astra_b_learning.json')['minimum_gain'])
        for i,s in enumerate(stems):
            expected=[box(b.category,data['options'][i*100+j],b.confidence) if use[i*100+j] else b for j,b in enumerate(base[s])]
            assert pred[s]==expected
        repeated=0;selected_total=0
        for i,s in enumerate(stems):
            ids=np.flatnonzero(use[i*100:(i+1)*100])+i*100
            coords=[(base[s][int(j-i*100)].category,*data['options'][j]) for j in ids]
            repeated+=len(coords)-len(set(coords));selected_total+=len(coords)
        action_diagnostics[mode]=dict(selected=selected_total,duplicate_local_endpoint_excess=repeated,
            by_anchor_quality={label:dict(n=int((use&m).sum()),utility_sum=float(data['delta'][use&m].sum()),
                improved=int((use&m&(data['lq']>data['aq']+1e-6)).sum()),harmed=int((use&m&(data['lq']<data['aq']-1e-6)).sum()))
                for label,m in [('below50',data['aq']<.5),('matched50',data['aq']>=.5),('high90',data['aq']>=.9)]})
    for p in (out/'scores').glob('*.json'):
        row=read(p);assert sha(out/'predictions'/f'{p.stem}.json.gz')==row['prediction_sha256']
        assert all(row['metrics'][k]==stats['results'][p.stem][k] for k in stats['keys'])
    seconds=read(sup/'results.json')['seconds']+sum(a['seconds'] for a in read(out/'execution.json')['attempts'])
    assert seconds<7200
    result=dict(passed=True,cpu_only=True,models=models,folds=5,donor_partition_class_scene_contract=True,
                null_control_counts=nulls,exact_model_replay=True,original_r29_unchanged=True,compute_seconds_including_replacement=seconds,
                action_diagnostics=action_diagnostics)
    save(out/'audit.json',result)
    files=sorted(p for p in out.rglob('*') if p.is_file() and p.suffix!='.zip' and p.name!='manifest.json')
    save(out/'manifest.json',dict(files={p.relative_to(out).as_posix():dict(bytes=p.stat().st_size,sha256=sha(p)) for p in files},
        source={str(p):sha(p) for p in Path('.').glob('r29_astra_*') if p.is_file()}))
    # Large predictions/models remain complete on Windows; export their hashes and all small evidence.
    small=[p for p in files if p.suffix in ('.json','.log','.txt','.ps1','.py')]+[out/'manifest.json']
    with zipfile.ZipFile(out/'summary_evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in small:z.write(p,p.relative_to(out).as_posix())
        for p in [sup/'results.json',sup/'frozen.json',src/'execution_audit.json',src/'execution_manifest.json']:
            z.write(p,'external/'+p.parent.name+'-'+p.name)
    print('R29B OOF/output audit passed; summary archive ready',flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=2):main()
