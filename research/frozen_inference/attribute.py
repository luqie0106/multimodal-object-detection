"""P13 paired coverage through the native P1 WBF/quality path. CPU only, no tuning."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse,json,time,resource,signal
from pathlib import Path
import numpy as np
from replay import load,streams,trace

def main(a):
    start=time.monotonic();cpu=time.process_time()
    signal.signal(signal.SIGALRM,lambda *_: (_ for _ in ()).throw(TimeoutError('A wall budget 1800s')));signal.alarm(1800)
    d=load(a);E=d['E'];P=d['P'];ss0,j0=streams(d);ss1,j1=streams(d,True)
    ref0=E.unpack(P.read(a.closeout/'results'/d['result']['context']/'predictions.json.gz'))
    ref1=E.unpack(P.read(a.root/'runs/ops/flip-tta-20261211/h600/P13-hflip/predictions.json.gz'))
    stages=['input','wbf','pre200','pool','ranked','nms','final']; rows=[];stats={};count={};parity={'images':0,'max_coord':0.,'max_score':0.}
    for t in (.90,.95):
        stats[str(t)]={k:0 for k in ['original_input','flip_input','new_flip_input','duplicate_high_iou','input_lost_at_wbf','new_input_lost_at_wbf','old_input_lost_at_wbf','old_final_lost','final_new','clusters_with_high_member','clusters_high_member_averaged_below','clusters_high_flip_member_averaged_below']}
        stats[str(t)]['stage']={arm:{s:dict(coverage=0,new_input_retained=0,old_input_retained=0,lost_from_previous=0,gained_from_previous=0) for s in stages} for arm in ('original','hflip')}
    from r9_cpu.util import same_class_iou
    for i,s in enumerate(d['stems']):
        gt=d['truth'][s];tr=[trace(d,s,ss0,j0,True),trace(d,s,ss1,j1,True)]
        for v,ref in zip(tr,(ref0,ref1)):
            expected=ref[s];actual=v['final']
            if len(actual)!=len(expected) or any(b.category!=c.category for b,c in zip(actual,expected)):raise ValueError('P13 replay membership differs: '+s)
            cd=max((max(abs(x-y) for x,y in zip(b.xywh,c.xywh)) for b,c in zip(actual,expected)),default=0.)
            sd=max((abs(b.confidence-c.confidence) for b,c in zip(actual,expected)),default=0.)
            if cd>1e-7 or sd>1e-7:raise ValueError('P13 material replay difference: '+s)
            parity['max_coord']=max(parity['max_coord'],cd);parity['max_score']=max(parity['max_score'],sd)
        parity['images']+=1
        q=[{k:E.quality(gt,v[k]) for k in stages} for v in tr]
        fliprows=sum([b[s] for n,b,w in ss1 if n.endswith('_flip')],[]);fq=E.quality(gt,fliprows)
        for t in (.90,.95):
            st=stats[str(t)];old=q[0]['input']>=t;new=(fq>=t)&~old;oldfinal=q[0]['final']>=t;newfinal=q[1]['final']>=t
            for key,value in [('original_input',old),('flip_input',fq>=t),('new_flip_input',new),('duplicate_high_iou',(fq>=t)&old),('input_lost_at_wbf',(q[1]['input']>=t)&(q[1]['wbf']<t)),('new_input_lost_at_wbf',new&(q[1]['wbf']<t)),('old_input_lost_at_wbf',old&(q[1]['wbf']<t)),('old_final_lost',oldfinal&~newfinal),('final_new',newfinal&~oldfinal)]:st[key]+=int(value.sum())
            for label,qq in zip(('original','hflip'),q):
                prev=None
                for k in stages:
                    hit=qq[k]>=t;v=st['stage'][label][k];v['coverage']+=int(hit.sum());v['new_input_retained']+=int((hit&new).sum());v['old_input_retained']+=int((hit&old).sum())
                    if prev is not None:v['lost_from_previous']+=int((prev&~hit).sum());v['gained_from_previous']+=int((~prev&hit).sum())
                    prev=hit
            for cb,ms,src in zip(tr[1]['wbf'],tr[1]['members'],tr[1]['sources']):
                mh=(same_class_iou(gt,ms)>=t).any(0);out=E.quality(gt,[cb])>=t
                if mh.any():
                    st['clusters_with_high_member']+=1;st['clusters_high_member_averaged_below']+=int((mh&~out).any())
                    fm=[b for b,k in zip(ms,src) if ss1[k][0].endswith('_flip')]
                    st['clusters_high_flip_member_averaged_below']+=int(((E.quality(gt,fm)>=t)&~out).any())
        for g in range(len(gt)):rows.append(dict(stem=s,gt=g,original={k:float(q[0][k][g]) for k in stages},hflip={k:float(q[1][k][g]) for k in stages},flip_input=float(fq[g])))
        if (i+1)%100==0:print('A',i+1,round(time.monotonic()-start,1),flush=True)
    (a.out/'gt-stages.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    result=dict(experiment='A-p13-hflip-attribution-20261211',statistics=stats,parity=parity,images=600,gt=4028,wall_s=time.monotonic()-start,cpu_s=time.process_time()-cpu,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,gpu_forwards=0,exit_code=0,decision='closed-mechanism-only',limitations=['GT-wise existence coverage permits prediction reuse; it is not AP or one-to-one recall.','Input means actual pre-WBF streams; some original historical caches already applied parent NMS.','Quality head changes scores only. Pool geometry equals ranked geometry; downstream NMS/rank loss cannot be attributed to the head alone.','Weight splitting, cluster association and coordinate averaging are coupled. No independent intervention distinguishes their separate causal effects.','Per-cluster losses can overlap per-GT; do not sum them as unique losses.'])
    (a.out/'results.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--views',type=Path,required=True);p.add_argument('--closeout',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
