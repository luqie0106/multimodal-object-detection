"""Bounded Round8 CPU cache study; never imports torch or runs inference."""
import os, sys
from pathlib import Path
if os.name != 'nt':
    raise RuntimeError('Windows CPU only')
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
THREADS = ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS')
for k in THREADS: os.environ[k] = '1'
import argparse, json, time, hashlib, gc
import psutil, numpy as np, joblib
from threadpoolctl import threadpool_limits, threadpool_info
import r15_score as P
import r38_r39_evaluate as E
from r38_r39_credit import credited
from postproc_eval import fuse, submit
from r9_cpu.d2_rt_duplicates_lib import nms

ROOT = Path('.')
OUT = None
KEYS = P.KEYS

def guard():
    assert 'torch' not in sys.modules
    assert psutil.Process().nice() == psutil.BELOW_NORMAL_PRIORITY_CLASS
    if psutil.virtual_memory().available < 2*2**30:
        raise RuntimeError('Less than 2 GiB available; stopping CPU study')

def write(name, obj):
    (OUT/name).parent.mkdir(parents=True,exist_ok=True)
    P.write(OUT/name, obj)

def main():
    global OUT
    ap=argparse.ArgumentParser(); ap.add_argument('--output',required=True,type=Path); a=ap.parse_args()
    OUT=a.output; OUT.mkdir(parents=True,exist_ok=False)
    start=time.monotonic(); psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    proc_before=[dict(pid=p.pid,cmdline=p.info['cmdline']) for p in psutil.process_iter(['name','cmdline']) if (p.info['name'] or '').lower().startswith('python')]
    spec=P.read('mmd_r38_r39_v16.json'); verified=E.check_assets(ROOT,spec)
    images=E.validation_images(E.checked(ROOT,spec['manifest']),Path('.'))
    stems=[p.stem for p in images]
    image_list_hash=hashlib.sha256(''.join(p.as_posix()+'\n' for p in images).encode()).hexdigest()
    truth,dims=E.truth_inputs(ROOT,spec,stems)
    auth=Path(__file__).with_name('sources')/'candidate_sidecars.txt'
    text=auth.read_text()+auth.with_name('round7_sidecars.txt').read_text(); decoder=json.JSONDecoder(); authoritative={}
    # Source contains concatenated named sidecars: parse complete JSON objects.
    pos=0
    while pos<len(text):
        pos=text.find('{',pos)
        if pos<0: break
        obj,end=decoder.raw_decode(text,pos); authoritative[obj['run']]=obj; pos=end
    admission=[]; banks={}
    for role in ('best','final'):
        for mode in ('none','zero','prev'):
            key=role+('' if mode=='none' else '-'+mode)
            name='route2-deimv2l-rgbir-1280-'+key
            path=Path('cache/route2-round8')/(name+'.json.gz'); side=path.with_suffix(''); meta=P.read(side)
            assert meta == authoritative[name], name+' sidecar differs from teammate commit'
            assert meta['candidate_sha256']==P.sha(path)
            assert meta['status']=='complete' and meta['run']==name and meta['model']=='DEIMv2-L RGB+IR (fuse)'
            assert meta['ir_mode']=='fuse' and meta['ir_override']==mode and meta['imgsz']==1280
            assert meta['holdout_sha256']==spec['manifest']['sha256']
            assert meta['image_count']==600 and meta['num_top_queries']==300
            assert meta['train_holdout_disjoint']==dict(train_images=1400,holdout_images=600,overlap=0)
            assert meta['checkpoint_epoch']==(79 if role=='best' else 99)
            expected_cp=('0f271d57ebcec623ee73eb173cfd2bece4e149db4068676477512fe12d58d5f7' if role=='best' else 'e888d72ed1cb1cf7751d115a7648e0059b95c6fca63f933c7f52c10a8b0d45ed')
            assert meta['checkpoint_sha256']==expected_cp
            bank=P.read_candidate_rows(path,stems)
            assert sum(map(len,bank.values()))==meta['candidates_total']
            assert image_list_hash==meta['image_list_sha256']
            banks[key]=bank
            admission.append(dict(path=str(path),bytes=path.stat().st_size,sha256=P.sha(path),sidecar_sha256=P.sha(side),metadata=meta,images=len(bank),rows=sum(map(len,bank.values()))))
    write('admission.json',dict(candidates=admission,authoritative_commit='c5d38821f13ded0ac08c649bc61665aa7b8e3095',source_sha256=P.sha(auth),candidate_bytes_verified=True,checkpoint_bytes_verified=False,checkpoint_identity='cross-checked teammate sidecars and training records, checkpoint not transferred'))
    records=E.baseline_streams(spec); names=[r['name'] for r in records]; weights=[r['weight'] for r in records]
    basebanks=[]
    for r in records:
        b=E.asset_bank(ROOT,r,stems)
        basebanks.append({s:nms(b[s],r['nms']) for s in stems} if r.get('nms') is not None else b)
    assert len(names)==19 and sum(weights)==20.5
    folds=P.read(E.checked(ROOT,spec['folds']))['folds']; fid={r['stem']:i for i,f in enumerate(folds) for r in f}
    heads=[joblib.load(E.checked(ROOT,r)) for r in spec['heads']]
    assert all(h.n_features_in_==32 for h in heads)
    prod=P.read('mmd_r34_production.json')
    assert P.sha('mmd_r34_production.json')=='f677f09b1b4fc3bb4ec74681e497e589a3a2a367fd6d9333ddf62380044afbb8'
    fullpath=Path('runs/ops/r34-x-full/endpoint/candidates.json.gz')
    assert P.sha(fullpath)==prod['model']['h600_candidate_sha256']
    full=P.read_candidate_rows(fullpath,stems)
    ref16=E.asset_bank(ROOT,spec['reference'],stems)
    study=E.checked(ROOT,prod['study']); sr=P.read(study)
    refpath=study.parent/'add4.json.gz'; assert P.sha(refpath)==sr['results']['add4']['prediction_sha256']
    ref20=E.unpack(P.read(refpath))
    # Existing 1024 Best and Final are different training trajectories, not size-only controls.
    for role in ('best','final'):
        p=Path('cache/route2-round8')/('route2-deimv2l-rgbir-1024-'+role+'.json.gz')
        meta=P.read(p.with_suffix('')); assert P.sha(p)==meta['candidate_sha256']
        assert meta==authoritative['route2-deimv2l-rgbir-1024-'+role]
        assert meta['holdout_sha256']==spec['manifest']['sha256'] and meta['ir_override']=='none'
        banks['1024-'+role]=P.read_candidate_rows(p,stems)
        admission.append(dict(path=str(p),sha256=P.sha(p),sidecar_sha256=P.sha(p.with_suffix('')),metadata=meta))
    write('inputs.json',admission)
    results={}; rawq={}; oldq={}; deltaq={}
    def record(label,rows,overlap):
        guard(); path=OUT/(label+'.json.gz'); E.save_bank(path,rows)
        score=E.metrics(truth,rows)
        results[label]=dict(metrics=score,prediction_sha256=P.sha(path),training_overlap=overlap,rows=sum(map(len,rows.values())))
        write('scores/'+label+'.json',results[label]); print(label,score['mAP50-95']*100,flush=True)
    record('V16',ref16,False); record('V20',ref20,True)
    assert abs(results['V16']['metrics']['mAP50-95']*100-59.432479)<1e-6
    assert abs(results['V20']['metrics']['mAP50-95']*100-65.199623)<1e-6
    replay=[0,0]
    # Baselines replay once; preserve original R6/R7 witnesses for every arm.
    n6,n7=names.index('R6'),names.index('R7')
    for i,s in enumerate(stems):
        per=[b[s] for b in basebanks]; w6,w7=per[n6],per[n7]; h=heads[fid[s]]
        assert credited(fuse(per,.75,weights),w6,w7,h)==ref16[s]; replay[0]+=1
        assert credited(fuse([*per,nms(full[s],.7)],.75,[*weights,4]),w6,w7,h)==ref20[s]; replay[1]+=1
    write('baseline_replay.json',dict(V16=replay[0],V20=replay[1]))
    for key,bank in banks.items():
        guard(); record(key+'-raw',{s:submit(bank[s],0) for s in stems},False)
        cases={b+'-'+arm:{} for b in ('V16','V20') for arm in (('add4','replaceR7') if key in ('best','final') else ('add4',))}
        cov={b:{str(t):dict(raw=0,nms=0,retained=0) for t in (.5,.75,.9,.95)} for b in ('V16','V20')}
        for i,s in enumerate(stems):
            if i%50==0: guard()
            per=[b[s] for b in basebanks]; w6,w7=per[n6],per[n7]; h=heads[fid[s]]; new=nms(bank[s],.7)
            for b in ('V16','V20'):
                pp=per if b=='V16' else [*per,nms(full[s],.7)]
                ww=weights if b=='V16' else [*weights,4]
                rows=credited(fuse([*pp,new],.75,[*ww,4]),w6,w7,h); cases[b+'-add4'][s]=rows
                if b+'-replaceR7' in cases:
                    replace=pp.copy(); replace[n7]=new
                    cases[b+'-replaceR7'][s]=credited(fuse(replace,.75,ww),w6,w7,h)
                if key in ('best','final'):
                    qo=E.quality(truth[s],sum(pp,[])); qr=E.quality(truth[s],bank[s]); qn=E.quality(truth[s],new); qf=E.quality(truth[s],rows)
                    for t in (.5,.75,.9,.95):
                        mask=(qo<t)&(qr>=t); rec=cov[b][str(t)]
                        rec['raw']+=int(mask.sum()); rec['nms']+=int((mask&(qn>=t)).sum()); rec['retained']+=int((mask&(qn>=t)&(qf>=t)).sum())
        for label,rows in cases.items(): record(key+'-'+label,rows,label.startswith('V20'))
        if key in ('best','final'): write(key+'-coverage.json',cov)
        del cases; gc.collect()
    write('report.json',dict(protocol='round8-fixed-cpu-v1',results=results,baseline_replay=replay,verified_assets=verified,
        source_sha256={str(p):P.sha(p) for p in [Path(__file__),auth,Path('r38_r39_credit.py'),Path('r38_r39_evaluate.py'),Path('postproc_eval.py'),Path('e05_competition_eval.py')]},
        resource=dict(numeric_threads=threadpool_info(),workers=0,priority=str(psutil.Process().nice()),peak_wset=psutil.Process().memory_info().peak_wset,torch_imported='torch' in sys.modules),process_before=proc_before,seconds=time.monotonic()-start,exit_code=0,
        limitations='V16 historical image holdout with selection/shared-scene bias; V20 contains Full H600 training and is diagnostic only; no head fitting, parameter search, Test1000, training or inference. Replacement changes proposal only, retains original R7 witness. 1024 and1280 are different training trajectories.'))
    guard()

if __name__=='__main__':
    with threadpool_limits(limits=1): main()
