"""P1 confound correction: native patch centers and converged identical L2/OvR objective.

Evaluation, folds, donors, features and alpha are fixed. No hyperparameter search.
Commands prepare/extract/fit operate only on a new corrected run directory.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import sys
import time
import warnings

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from research.align_next import ir_probe as P
import numpy as np

ALPHA=1e-4
MAX_ITER=2000
TOL=1e-6
GRAD_TOL=2e-5
ORIGINAL=P.ROOT_DEFAULT/'runs/research/align_next_p1_20261208'
FITTING_STARTED=0.
MAX_CPU_SECONDS=7200


def roi_pool_centered(features,boxes,torch):
    if not len(boxes): return np.empty((0,int(features[0].shape[1])),dtype=np.float32)
    pooled=[]
    for fmap in features:
        fmap=fmap.float();fh,fw=fmap.shape[-2:]
        box=torch.as_tensor(boxes,dtype=torch.float32,device=fmap.device)
        q=(torch.arange(3,dtype=torch.float32,device=fmap.device)+.5)/3
        xs=box[:,0,None]+(box[:,2]-box[:,0])[:,None]*q[None]
        ys=box[:,1,None]+(box[:,3]-box[:,1])[:,None]*q[None]
        xx=xs[:,None,:].expand(-1,3,-1).reshape(len(box),9)*(fw/P.INPUT_SIZE)-.5
        yy=ys[:,:,None].expand(-1,-1,3).reshape(len(box),9)*(fh/P.INPUT_SIZE)-.5
        grid=torch.stack((2*xx/max(fw-1,1)-1,2*yy/max(fh-1,1)-1),-1).view(1,len(box),9,2)
        sampled=torch.nn.functional.grid_sample(fmap,grid,mode='bilinear',padding_mode='border',align_corners=True)
        pooled.append(sampled[0].mean(-1).transpose(0,1).float().cpu().numpy())
    return np.mean(np.stack(pooled),axis=0).astype(np.float32,copy=False)


def objective(wb,x,y,weight):
    from scipy.special import expit
    w,b=wb[:-1],wb[-1];margin=x@w+b
    value=float(np.sum(weight*(np.logaddexp(0,margin)-y*margin))/len(y)+ALPHA/2*np.dot(w,w))
    residual=weight*(expit(margin)-y)/len(y)
    return value,np.r_[x.T@residual+ALPHA*w,residual.sum()]


def fit_one(x,y,weight):
    from sklearn.linear_model import LogisticRegression
    from sklearn.exceptions import ConvergenceWarning
    # sklearn minimizes sum(weight * logistic loss) + ||w||²/(2C).
    # C=1/(alpha*n) is exactly SGD's mean weighted loss + alpha*||w||²/2.
    model=LogisticRegression(C=1/(ALPHA*len(y)),solver='lbfgs',max_iter=MAX_ITER,tol=TOL,fit_intercept=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always',ConvergenceWarning)
        model.fit(x,y,sample_weight=weight)
    value,grad=objective(np.r_[model.coef_[0],model.intercept_[0]],x,y,weight)
    conv=[str(w.message) for w in caught if issubclass(w.category,ConvergenceWarning)]
    niter=int(model.n_iter_[0]);gradmax=float(np.max(np.abs(grad)))
    return model,{'n_iter':niter,'max_iter':MAX_ITER,'objective':value,'objective_gradient_max_abs':gradmax,
                  'convergence_warning':bool(conv),'warning_messages':conv,
                  'converged':not conv and niter<MAX_ITER and gradmax<=GRAD_TOL}


def fit_oof_lbfgs(features,labels,images,folds,metric,status_phase='probe_fit',condition='unknown'):
    from sklearn.preprocessing import StandardScaler
    from scipy.special import expit,log_expit,logsumexp
    out=P.ACTIVE_OUT
    classes=np.array([1]) if metric=='binary' else np.arange(12)
    oof=np.full(len(labels),np.nan) if metric=='binary' else np.full((len(labels),12),np.nan)
    protocol=json.loads((out/'correction_protocol.json').read_text())
    for fold in folds:
        if time.monotonic()-FITTING_STARTED>MAX_CPU_SECONDS:raise TimeoutError('Fixed 7200s CPU fit budget reached; completed folds retained')
        P.trim_process_memory();P.enforce_memory_guard(P.process_rss_mib(),P.memory_snapshot(),'corrected-fit')
        P.update_status('running',f'{status_phase}-{metric}-{condition}-fold-{fold["fold"]}','fixed_objective_lbfgs')
        tr=np.flatnonzero(np.isin(images,fold['train_image_indices']));va=np.flatnonzero(np.isin(images,fold['valid_image_indices']))
        key=f'{status_phase}-{metric}-{condition}-{fold["fold"]}'
        cache=out/'fold_cache'/f'{key}.npz';meta=cache.with_suffix('.json');cache.parent.mkdir(exist_ok=True)
        ident={'protocol':P.sha_json(protocol),'feature_manifest':P.sha_file(out/'feature_manifest.json'),'key':key,'validation_rows':va.tolist()}
        if meta.exists():
            row=json.loads(meta.read_text());assert row['identity']==ident and P.sha_file(cache)==row['sha256']
            with np.load(cache,allow_pickle=False) as z:oof[va]=z['prediction']
            P.FIT_DIAGNOSTICS.append(row['diagnostic']);continue
        scaler=StandardScaler();xtr=scaler.fit_transform(features[tr]).astype(np.float64);xva=scaler.transform(features[va]).astype(np.float64)
        margins=[];models=[];fits=[]
        for cls in classes:
            y=(labels[tr]==cls).astype(np.float64);positive=int(y.sum());n=len(y)
            if positive==0 or positive==n:raise ValueError('Training fold misses required class')
            if metric=='binary':weight=np.where(y==1,n/(2*positive),n/(2*(n-positive)))
            else:weight=np.where(y==1,n/(12*positive),1.) # exact sklearn SGDClassifier OvR semantics
            model,info=fit_one(xtr,y,weight);fits.append(dict(class_id=int(cls),**info))
            margins.append(model.decision_function(xva));models.append(model)
        logits=np.stack(margins,axis=1)
        if metric=='binary':prediction=expit(logits[:,0])
        else:
            logp=log_expit(logits);prediction=np.exp(logp-logsumexp(logp,axis=1,keepdims=True))
        assert np.isfinite(prediction).all()
        diag={'metric':metric,'roi_factor':status_phase.removeprefix('roi-'),'condition':condition,'fold':int(fold['fold']),
              'n_iter':max(f['n_iter'] for f in fits),'max_iter':MAX_ITER,'converged':all(f['converged'] for f in fits),
              'convergence_warning':any(f['convergence_warning'] for f in fits),'warning_messages':[m for f in fits for m in f['warning_messages']],
              'solver':'L-BFGS, original SGD L2/OvR objective, no hyperparameter search','class_fits':fits}
        with cache.with_suffix('.tmp').open('wb') as stream:
            np.savez(stream,prediction=prediction,validation_rows=va,coef=np.stack([m.coef_[0] for m in models]),
                     intercept=np.array([m.intercept_[0] for m in models]),scaler_mean=scaler.mean_,scaler_scale=scaler.scale_)
        os.replace(cache.with_suffix('.tmp'),cache)
        P.write_json(meta,{'identity':ident,'sha256':P.sha_file(cache),'diagnostic':diag})
        P.FIT_DIAGNOSTICS.append(diag);oof[va]=prediction
        del xtr,xva,models
    assert np.isfinite(oof).all()
    return oof


def admission(out):
    import torch
    from scipy.optimize import check_grad
    torch.set_num_threads(2)
    x=(torch.arange(64,dtype=torch.float32)+.5)*16;yy,xx=torch.meshgrid(x,x,indexing='ij')
    fmap=torch.stack((xx,yy))[None];boxes=np.array([[255,255,257,257],[511,511,513,513]],dtype=np.float32)
    pooled=roi_pool_centered([fmap]*3,boxes,torch);expected=(boxes[:,:2]+boxes[:,2:])/2
    assert np.allclose(pooled,expected,atol=1e-4)
    rng=np.random.default_rng(20261209);x=rng.normal(size=(100,8));y=(rng.random(100)>.7).astype(float);weight=np.where(y==1,1.7,1.)
    at=rng.normal(size=9)*.1
    err=check_grad(lambda w:objective(w,x,y,weight)[0],lambda w:objective(w,x,y,weight)[1],at)
    assert err<1e-6
    model,fit=fit_one(x,y,weight);assert fit['converged']
    from sklearn.linear_model import SGDClassifier
    # Check loss/class-weight semantics from the installed SGD implementation.
    source=__import__('inspect').getsource(SGDClassifier._fit_multiclass)
    assert 'self._expanded_class_weight[i]' in source
    assert not torch.cuda.is_initialized()
    P.write_json(out/'admission.json',{'status':'passed','coordinate_ramp_expected':expected.tolist(),'coordinate_ramp_actual':pooled.tolist(),
      'objective_gradient_check_error':float(err),'solver_fit':fit,'cuda_initialized':False,'sgd_multiclass_source_sha256':hashlib.sha256(source.encode()).hexdigest()})


def prepare(a):
    out=a.out;out.mkdir(parents=True,exist_ok=False)
    old=ORIGINAL
    shutil.copy2(old/'plan.json',out/'plan.json')
    protocol={'schema':'p1-confound-correction-v1','original_plan_sha256':json.loads((old/'plan.json').read_text())['plan_sha256'],
      'plan_file_sha256':P.sha_file(old/'plan.json'),'base_script_sha256':P.sha_file(Path(P.__file__)),'wrapper_sha256':P.sha_file(Path(__file__)),
      'geometry':'input coordinate / patch stride minus 0.5; other ROI operations unchanged','solver':'L-BFGS per binary/OvR head',
      'alpha':ALPHA,'C_formula':'1/(alpha*n_training_rows)','class_weights':'same SGD binary balanced / multiclass OvR positive n/(12*npositive), negative1',
      'max_iter':MAX_ITER,'solver_tol':TOL,'objective_gradient_max_abs_required':GRAD_TOL,'cpu_stage_budget_seconds':MAX_CPU_SECONDS,
      'gpu_stage_budget_seconds':900,'fixed_plan_donors_capacity_controls_evaluation_unchanged':True,
      'protocol_changes':['correct patch-center geometry','solve same fixed regularized objective to convergence; no lambda search'],
      'repeats':'one corrected extraction required: old pooled vectors cannot reconstruct shifted ROI samples',
      'scope':'Train1400 only; no H600 or Test1000; separate outputs preserve original'}
    P.write_json(out/'correction_protocol.json',protocol)
    admission(out)


def main():
    global FITTING_STARTED
    assert sys.platform=='linux' and socket.gethostname()=='luqie-TX-linux'
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','extract','fit']);p.add_argument('--out',type=Path,required=True);p.add_argument('--root',type=Path,default=P.ROOT_DEFAULT)
    a=p.parse_args()
    if a.command=='prepare':prepare(a);return 0
    protocol=json.loads((a.out/'correction_protocol.json').read_text())
    assert P.sha_file(Path(__file__))==protocol['wrapper_sha256']
    assert P.sha_file(Path(P.__file__))==protocol['base_script_sha256']
    assert P.sha_file(a.out/'plan.json')==protocol['plan_file_sha256']
    P.roi_pool=roi_pool_centered;P.fit_oof=fit_oof_lbfgs
    P.EXPERIMENT_ID='mmd-align-ir-probe-corrected-20261209'
    P.ACTIVE_OUT=a.out;P.FIT_DIAGNOSTICS=[];P.GPU_SECONDS_CAP=900
    FITTING_STARTED=time.monotonic()
    if a.command=='fit':assert os.environ.get('CUDA_VISIBLE_DEVICES') in ('','-1')
    try:
        result=P.run_all(a)
        if a.command=='extract':
            result['correction_protocol_sha256']=P.sha_file(a.out/'correction_protocol.json')
            P.write_json(a.out/'extract_complete.json',{'status':'completed','exit_code':0,**result})
        else:
            result['correction_protocol']=protocol
            P.write_json(a.out/'results.json',result)
            P.write_json(a.out/'complete.json',{'status':'completed','exit_code':0,'stage':'run','plan_sha256':result['plan_sha256'],
                'decisions':result['decisions'],'fit_convergence':{k:v for k,v in result['fit_convergence'].items() if k!='details'},'resources':result['resources'],
                'results_sha256':P.sha_file(a.out/'results.json'),'script_sha256':P.sha_file(Path(__file__))})
        P.update_status('completed',a.command,'correction_stage_complete',exit_code=0)
        return 0
    except Exception as e:
        import traceback
        P.write_json(a.out/f'{a.command}_failure.json',{'error':repr(e),'traceback':traceback.format_exc(),'gpu_elapsed_seconds':time.time()-P.GPU_RUN_STARTED if P.GPU_RUN_STARTED else 0})
        P.update_status('failed',a.command,str(e),exit_code=1);raise

if __name__=='__main__':raise SystemExit(main())
