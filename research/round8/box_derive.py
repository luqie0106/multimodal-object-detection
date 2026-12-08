"""Summarize saved arrays only; never repeat IoU, fusion, scoring or inference."""
import os,sys
from pathlib import Path
if os.name!='nt':raise RuntimeError('Windows CPU only')
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
os.environ['CUDA_VISIBLE_DEVICES']='-1'
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import argparse,json
import numpy as np,psutil
from threadpoolctl import threadpool_limits,threadpool_info
import r15_score as P

def run(a):
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    summary=P.read(a.source/'summary.json');assert summary['exit_code']==0
    z=np.load(a.source/'aligned_gt.npz',allow_pickle=False);TS=(.5,.75,.9,.95)
    q=lambda key:z['q__'+key]
    pair={};ir={};direction={}
    for base in ('V16','V20'):
        pair[base]={}
        for t in TS:
            old=q(base+'_input')>=t;best=q('Best_nms')>=t;final=q('Final_nms')>=t
            pair[base][str(t)]=dict(best_only_new=int((~old&best&~final).sum()),final_only_new=int((~old&~best&final).sum()),both_new=int((~old&best&final).sum()),union_new=int((~old&(best|final)).sum()))
    for parent in ('Best','Final'):
        ir[parent]={}
        for control in ('zero','prev'):
            ir[parent][control]={}
            for t in TS:
                real=q(parent)>=t;ctrl=q(parent+'_'+control)>=t
                ir[parent][control][str(t)]=dict(true_only=int((real&~ctrl).sum()),control_only=int((~real&ctrl).sum()),both=int((real&ctrl).sum()),true_new_vs_V16=int((real&~ctrl&(q('V16_input')<t)).sum()),true_new_vs_V20=int((real&~ctrl&(q('V20_input')<t)).sum()))
    for left,right in [('Best','Final'),('Best','R7'),('Final','R7'),('Best','Full'),('Final','Full'),('Final','Final_zero'),('Final','Final_prev')]:
        x=z['residual__'+left][:,:2];y=z['residual__'+right][:,:2];xn=np.linalg.norm(x,axis=1);yn=np.linalg.norm(y,axis=1);mask=np.isfinite(xn)&np.isfinite(yn)&(xn>0)&(yn>0);c=(x[mask]*y[mask]).sum(1)/(xn[mask]*yn[mask]);direction[left+'__'+right]=dict(common_nonzero=len(c),opposite_halfplane=int((c<0).sum()),same_halfplane=int((c>0).sum()),mean_cosine=float(c.mean()) if len(c) else None)
    # Compare new final error census with archived V16 census; no baseline recomputation.
    oldpath=Path('runs/research/mmd-r35-astra/census-01/evidence/summary.json')
    assert P.sha(oldpath)=='916287ec0da33faa2e7227d42769d8371a6662ad2e2f00792607684973efee64'
    old=P.read(oldpath)['detection_errors'];errors={}
    for case in ('Best-V16','Final-V16'):
        errors[case]={}
        for t in TS:
            before=old[str(t)]['counts']['top20'];after=summary['cases'][case]['detection_errors'][str(t)]['top20'];errors[case][str(t)]={k:int(after.get(k,0)-before.get(k,0)) for k in set(before)|set(after)}
    assert 'torch' not in sys.modules
    P.write(a.source/'derived.json',dict(post_nms_new_information=pair,ir_dependence=ir,center_direction=direction,top20_error_delta_vs_archived_V16=errors,source_summary_sha256=P.sha(a.source/'summary.json'),source_arrays_sha256=P.sha(a.source/'aligned_gt.npz'),derive_source_sha256=P.sha(__file__),resource=dict(threads=threadpool_info(),workers=0,priority=str(psutil.Process().nice()),torch_imported=False),exit_code=0))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--source',type=Path,required=True);a=ap.parse_args()
    with threadpool_limits(limits=1):run(a)
