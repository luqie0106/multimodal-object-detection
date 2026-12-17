"""H600 fixed S0 factorial. Reuse Stage 2 (.npz or group points) and K single caches."""
import sys,os,json,gzip,time,resource
from pathlib import Path
from types import SimpleNamespace
job=Path(__file__).resolve().parent
run=Path.cwd()/'runs/research'
src=run/'mature-replay-20261217a/stage2'
sys.path.insert(0,str(src))
import core as O
sys.path[:0]=[str(run/'r20-lgf-20261215a/src'),str(run/'rf2-a-to-f-20261216a/src')]
import clusters as c
import s_pair
from e05_competition_eval import score_competition
from r9_cpu.d2_rt_duplicates_lib import nms
E=O.E
names=O.stems
read=O.P.read
pools=('P2E2','P13E2')
def load(name):
    d=src/'exports'/name
    m=read(d/'native.meta.json')
    assert m['endpoint']==name and m['phase']=='H600' and m['train_split']=='A700'
    assert m['train_image_overlap']==0 and m['images']==600 and m['native_sha256']==O.C.sha(d/'native.json.gz')
    rows=read(d/'native.json.gz')
    assert set(rows)==set(names)
    return E.unpack(rows)
def filter_slot(full,patch=None):
    return {s:nms([b for b in rows+(patch.get(s,[]) if patch else []) if b.confidence>=.001],.70)
            for s,rows in full.items()}
def paired(a,b):
    def tagged(src,label):
        ids={id(v):i for i,v in enumerate(src)}
        return [(v,((label,ids[id(v)]),)) for v in nms([v for v in src if v.confidence>=.001],.70)]
    pairs={}
    for s in names:
        q,_=s_pair.fused(SimpleNamespace(c=c),tagged(a[s],'RF0'),tagged(b[s],'RF1'))
        pairs[s]=[x for x,_ in q]
    return pairs
def infer(s,F,R):
    slots=[bank[s] for _,bank,_ in O.streams]
    if F is not None:slots[O.ix['ECDet']]=F[s]
    if R is not None:slots[O.ix['RF']]=R[s]
    return O.compose(slots,s,'REF')['REF']
def emit(name,v):
    path=job/name
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)
def main():
    assert len(names)==600 and len(O.streams)==25 and O.ww[O.ix['RF']]==4 and O.ww[O.ix['ECDet']]==2
    for p in pools:
        O.switch(p)
        for s in names[::50]:
            assert list(infer(s,None,None))==O.refs[p][s],(s,p)
    r0=load('RF0')
    rf0=filter_slot(r0)
    have=lambda k:(src/'exports'/k/'native.meta.json').is_file()
    rf01=paired(r0,load('RF1')) if have('RF1') else None
    del r0
    fa=load('F_A')
    dense=load('DENSE') if have('DENSE') else None
    ir=E.unpack(read(O.IRX)['rows'])
    kroot=run/'z-roi-k-mature-20261216a'
    assert O.C.sha(kroot/'crops.jsonl.gz')==read(kroot/'forward.json')['crop_sha']
    with gzip.open(kroot/'crops.jsonl.gz') as f:
        kh=E.unpack({s:[row for _,_,_,row,status in a if status=='kept'] for s,a in map(json.loads,f)})
    assert len(kh)==563 and set(kh)<=set(names)
    ka=None
    if (job/'crop.json').exists():
        meta=read(job/'crop.json')
        assert O.C.sha(job/'A-crops.jsonl.gz')==meta['sha']
        with gzip.open(job/'A-crops.jsonl.gz') as f:ka=E.unpack(dict(map(json.loads,f)))
        assert set(ka)==set(meta['windows']) and set(ka)<=set(names)
    ready={}
    recovery=src.with_name('stage2-recovery')
    terminal=read(recovery/'complete.json')
    path=recovery/'results'/'primary-metrics.json'
    if path.is_file():
        assert O.C.sha(path)==terminal['asset_sha'][str(path.relative_to(recovery))]
        report=read(path)
        assert report['assets']==O.C.sha(recovery/'results'/'primary-predictions.json')
        for key,x in report['groups'].items():
            if key.split('/')[0] in pools:ready[key]=float(x['AP'][0])
    for group in ('primary','dense','rf'):
        original=src/'results'/(group+'-metrics.json')
        if original.is_file():
            for key,x in read(original)['groups'].items():
                if key.split('/')[0] in pools:ready.setdefault(key,float(x['AP'][0]))
    gt,_=E.truth_inputs(Path.cwd(),O.spec,names)
    assert sum(map(len,gt.values()))==4028
    scores={p:{} for p in pools}
    for p in pools:
        scores[p]['REF']=O.scope[p]['irx_pct']['mAP50-95']
        for k in ('DENSE','RF01','DENSE+RF01','F_A','RF0'):
            if p+'/'+k in ready:scores[p][k]=ready[p+'/'+k]
    cache_dir=job/'mixed-cached'
    mixed=cache_dir/'manifest.json'
    if mixed.is_file():
        m=read(mixed)
        assert m['result'] in {'complete','engineering_stop'} and m['gpu_lock_seconds']==0
        for rel,dig in m['inputs'].items():
            assert O.C.sha(Path.cwd()/rel)==dig,rel
        allowed={'IRX_K1400','DENSE_K1400','IRX_K1400_RF01','DENSE_K1400_RF01'}
        for key,dig in m['completed'].items():
            pool,tag=key.split('/')
            assert pool in pools and tag in allowed
            file=cache_dir/(pool+'-'+tag+'.json')
            assert O.C.sha(file)==dig
            scores[pool][tag]=100*read(file)['mAP50-95']
    emit('inherited.json',scores)
    def evaluate(tag,F,R):
        for p in pools:
            if tag in scores[p]:continue
            O.switch(p)
            pred={s:infer(s,F,R) for s in names}
            met=score_competition(gt,pred)
            scores[p][tag]=100*met['mAP50-95']
            emit(p+'-'+tag+'.json',met)
            emit('points.json',scores)
            print('POINT',p,tag,scores[p][tag],'cpu_s',time.process_time(),'rss_kib',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
    # D, R and DR exact Stage 2 controls. Complete missing CPU scores only from sealed valid inputs.
    if dense is not None:
        dn=filter_slot(dense)
        evaluate('DENSE',dn,None)
    if rf01 is not None:
        evaluate('RF01',None,rf01)
        if dense is not None:evaluate('DENSE+RF01',dn,rf01)
    # Strong-context deployment proxy. K is always the same Train1400 RGB view.
    ik=filter_slot(ir,kh)
    evaluate('IRX_K1400',ik,None)
    if dense is not None:
        dk=filter_slot(dense,kh)
        if rf01 is not None:evaluate('DENSE_K1400_RF01',dk,rf01)
        evaluate('DENSE_K1400',dk,None)
    if rf01 is not None:evaluate('IRX_K1400_RF01',ik,rf01)
    # Same A700 F_A origin as in B700, in both actual 25-stream pools.
    fa0=filter_slot(fa)
    evaluate('FA_RF0',fa0,rf0)
    if ka is not None:
        fak=filter_slot(fa,ka)
        evaluate('FA_KA_RF0',fak,rf0)
        if dense is not None:
            dak=filter_slot(dense,ka)
            if rf01 is not None:evaluate('DENSE_KA_RF01',dak,rf01)
            evaluate('DENSE_KA_RF0',dak,rf0)
        if rf01 is not None:evaluate('FA_KA_RF01',fak,rf01)
    if dense is not None:evaluate('DENSE_RF0',dn,rf0)
    if rf01 is not None:evaluate('FA_RF01',fa0,rf01)
    # Same native Train1400 RGB parent + its own crop vs archived RGB, no IRX substitution ambiguity.
    rgb=run/'ecdet_x_migration_20261209/formal-final-20261209a/final_export/final_ema_h600_raw_top300.json'
    assert O.C.sha(rgb)=='ce201580dae3ba6c176811f4306c4f6ba2fb4e6d74d5b40ba21dcc9121e19dc0'
    evaluate('RGB1400_K1400',filter_slot(E.unpack(read(rgb)['rows']),kh),None)
    for p in pools:scores[p]['RGB1400']=O.scope[p]['reference_pct']['mAP50-95']
    emit('points.json',scores)
    summarize(scores)
    if dense is None or rf01 is None or ka is None:
        raise RuntimeError('Missing sealed inputs, partial results only. See transfer and stage2 receipts.')
def summarize(scores):
    cubes={'mixed':['REF','DENSE','RF01','IRX_K1400','DENSE+RF01','DENSE_K1400','IRX_K1400_RF01','DENSE_K1400_RF01'],
           'matched':['FA_RF0','DENSE_RF0','FA_RF01','FA_KA_RF0','DENSE+RF01','DENSE_KA_RF0','FA_KA_RF01','DENSE_KA_RF01']}
    b={'0':43.301305651336754,'D':43.46955419800717,'R':43.6222163725497,'K':43.74771771474765,
       'DR':43.782732684633814,'DK':43.81864791132102,'RK':43.94090679899937,'DRK':44.06088321507899}
    report={'B700':b}
    for p,v in scores.items():
        rows=report[p]={}
        for cube,keys in cubes.items():
            z={k:v[tag] for k,tag in zip(b,keys) if tag in v}
            if len(z)!=8:
                rows[cube]={'incomplete':z}; continue
            result=dict(overall=z,delta_pp={k:q-z['0'] for k,q in z.items()},
                        order=sorted(z,key=z.get,reverse=True),triple_vs_pairs={k:z['DRK']-z[k] for k in ('DR','DK','RK')})
            if cube=='matched':
                result['reversals_vs_B700']=[(k,l) for k in b for l in b if b[k]>b[l] and z[k]<z[l]]
            rows[cube]=result
        rows['K_on_RGB1400_pp']=v['RGB1400_K1400']-v['RGB1400']
    emit('factorial.json',report)
if __name__=='__main__':main()
