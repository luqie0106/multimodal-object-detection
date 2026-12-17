"""CPU-only pre-scoring of the existing K mixed cube; no recipe changes."""
import os,sys,json,gzip,time,resource,signal
started=time.monotonic()
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import score as S
from score import O
from e05_competition_eval import score_competition
here=Path(__file__).resolve().parent
out=here/'mixed-cached'
recovery=S.src.with_name('stage2-recovery')
srcpred=recovery/'results'/'primary-predictions.json'
srcmet=recovery/'results'/'primary-metrics.json'
kroot=S.run/'z-roi-k-mature-20261216a'
cache=kroot/'crops.jsonl.gz'
read=S.read
sha=O.C.sha
cpu=time.process_time
names=('IRX_K1400','DENSE_K1400','IRX_K1400_RF01','DENSE_K1400_RF01')
def emit(dst,data):
    path=out/dst
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)
def provenance():
    p=read(srcmet)
    assert p['assets']==sha(srcpred)
    assert sha(cache)==read(kroot/'forward.json')['crop_sha']
    return {str(v.relative_to(Path.cwd())):sha(v) for v in [
        here/'score.py',Path(__file__).resolve(),S.src/'core.py',srcpred,srcmet,cache,O.IRX,
        *(S.src/'exports'/tag/'native.meta.json' for tag in ('DENSE','RF0','RF1'))]}
def run():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    resource.setrlimit(resource.RLIMIT_CPU,(895,900))
    for stop in (signal.SIGTERM,signal.SIGXCPU):
        signal.signal(stop,lambda n,f:(_ for _ in ()).throw(InterruptedError(n)))
    out.mkdir(exist_ok=True)
    assert not (out/'manifest.json').exists(),'single continuation only'
    source=provenance()
    manifest={'inputs':source,'completed':{},'result':'running'}
    emit('manifest.json',manifest)
    try:
        dense=S.load('DENSE')
        rf=S.paired(S.load('RF0'),S.load('RF1'))
        ir=O.E.unpack(read(O.IRX)['rows'])
        with gzip.open(cache) as f:
            kh=O.E.unpack({s:[row for _,_,_,row,status in a if status=='kept'] for s,a in map(json.loads,f)})
        assert len(kh)==563 and set(kh)<=set(S.names)
        dn=S.filter_slot(dense)
        ik=S.filter_slot(ir,kh)
        dk=S.filter_slot(dense,kh)
        del dense,ir,kh
        # Validate inherited same-arm geometry/score against the exact sealed producer rows.
        import pickle
        hashes=read(srcpred)['predictions']
        metrics=read(srcmet)['groups']
        results={}
        work=dict(zip(names,((ik,None),(dk,None),(ik,rf),(dk,rf))))
        for p in S.pools:
            O.switch(p)
            check_stems=S.names[::50]
            for s in check_stems:
                assert list(S.infer(s,None,None))==O.refs[p][s],(p,s,'REF')
            for tag,F,R in (('DENSE',dn,None),('RF01',None,rf),('DENSE+RF01',dn,rf)):
                pred=S.src/'results'/f'primary-{p}-{tag}.pkl'
                assert sha(pred)==hashes[p+'/'+tag]
                with pred.open('rb') as fp:
                    old=pickle.load(fp)
                for s in check_stems:
                    assert list(S.infer(s,F,R))==list(old[s]),(p,tag,s,'sealed replay drift')
            results[p]={'REF':O.scope[p]['irx_pct']['mAP50-95']}
            results[p].update({tag:float(metrics[p+'/'+tag]['AP'][0]) for tag in ('DENSE','RF01','DENSE+RF01')})
        gt,_=O.E.truth_inputs(Path.cwd(),O.spec,S.names)
        assert len(S.names)==len(gt)==600 and sum(map(len,gt.values()))==4028
        for p in S.pools:
            O.switch(p)
            for tag,(F,R) in work.items():
                pred={s:S.infer(s,F,R) for s in S.names}
                met=score_competition(gt,pred)
                key=f'{p}-{tag}.json'
                emit(key,met)
                manifest['completed'][p+'/'+tag]=sha(out/key)
                emit('manifest.json',manifest)
                results[p][tag]=100*met['mAP50-95']
                emit('points.json',results)
                print('POINT',p,tag,results[p][tag],cpu(),flush=True)
        manifest['result']='complete'
    except Exception as e:
        manifest['result']='engineering_stop';manifest['error']=repr(e)
        raise
    finally:
        manifest.update(cpu_core_seconds=cpu(),wall_seconds=time.monotonic()-started,gpu_lock_seconds=0,
                        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        emit('manifest.json',manifest)
if __name__=='__main__':run()
