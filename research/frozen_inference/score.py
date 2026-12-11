"""Fixed H600 comparisons and GT-free crop routing. Uses frozen scorer and scene bootstrap."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse,json,time,resource,sys
from pathlib import Path
import numpy as np
from replay import load,streams,trace,METRICS,IOU_INDEX
ROOT=Path('/home/luqie/projects/mmd')

def write(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=1,allow_nan=False)+'\n')

def boot(d,preds,control):
    from dfine_bootstrap import Prepared
    stems=d['stems'];scene={r['stem']:r['scene'] for rows in d['folds'] for r in rows};scenes=sorted(set(scene.values()));sid=np.array([scenes.index(scene[s]) for s in stems])
    draws=np.random.default_rng(20261207).multinomial(len(scenes),np.full(len(scenes),1/len(scenes)),size=600)[:,sid]
    fw=[np.array([int(d['fold'][s]==i) for s in stems]) for i in range(5)]
    def calc(p):
        v=Prepared(p,d['truth'],stems)
        return np.array([v.evaluate(x) for x in draws]),np.array([v.evaluate(x) for x in fw])
    base,bf=calc(preds[control]);result={}
    for name,p in preds.items():
        met=d['E'].metrics(d['truth'],p)
        if name==control:v,f=base,bf
        else:v,f=calc(p)
        dv=100*(v-base);df=100*(f-bf)
        result[name]=dict(metrics={k:met[k] for k in METRICS},fold_metrics=[dict(mAP=float(x.mean()),AP90=float(x[8]),AP95=float(x[9])) for x in f],fold_delta_mAP_pp=df.mean(1).tolist(),paired={})
        for k in METRICS:
            z=dv.mean(1) if k=='mAP50-95' else dv[:,IOU_INDEX[k]]
            result[name]['paired'][k]=dict(ci95_pp=np.percentile(z,[2.5,97.5]).tolist(),fraction_positive=float((z>0).mean()))
        print('SCORED',name,result[name]['metrics'],flush=True)
    return result

def masks(d):
    # GT used only AFTER inference to describe full-image borders vs internal targets.
    border={};inside={};dims={Path(p['file_name']).stem:(p['width'],p['height']) for p in d['P'].read(ROOT/'runs/data/mmd-r11-coco/val.json')['images']}
    for s,gt in d['truth'].items():
        w,h=dims[s];margin=np.array([b.xyxy for b in gt]).reshape(-1,4);edge=(margin[:,0]<8/1024)|(margin[:,1]<8/1024)|(margin[:,2]>1-8/1024)|(margin[:,3]>1-8/1024)
        border[s]=edge;inside[s]=~edge
    return dict(border=border,interior=inside)

def coverage(d,inputs,new,finals,control):
    E=d['E'];out={};strata=masks(d)
    for t in (.90,.95):
        counts={k:dict(gt=0,existing_covered=0,new_covered=0,novel=0,novel_retained={n:0 for n in finals},final_covered={n:0 for n in finals},lost_control={n:0 for n in finals}) for k in ['all',*strata]}
        for s in d['stems']:
            gt=d['truth'][s];old=E.quality(gt,inputs[s])>=t;fresh=E.quality(gt,new.get(s,[]))>=t;novel=fresh&~old
            qs={n:E.quality(gt,b[s])>=t for n,b in finals.items()}
            for label,m in [('all',np.ones(len(gt),bool)),*[(k,v[s]) for k,v in strata.items()]]:
                c=counts[label];c['gt']+=int(m.sum());c['existing_covered']+=int((old&m).sum());c['new_covered']+=int((fresh&m).sum());c['novel']+=int((novel&m).sum())
                for n,q in qs.items():c['novel_retained'][n]+=int((novel&q&m).sum());c['final_covered'][n]+=int((q&m).sum());c['lost_control'][n]+=int((qs[control]&~q&m).sum())
        out[str(t)]=counts
    return out

def taskB(a,d):
    E=d['E'];P=d['P'];from_post=E.unpack(P.read(a.candidates));shift={s:d['nms'](from_post[s],.7) for s in d['stems']}
    from postproc_eval import fuse
    singles={name:{} for name in ['A-original-flip','B-original-shift','C-original-flip-shift']}
    ss,job=streams(d,True,shift)
    strong0=E.unpack(P.read(ROOT/'runs/ops/flip-tta-20261211/h600/P13-hflip/predictions.json.gz'));strong={}
    rawinput={};fused={}
    ssbase,_=streams(d,True)
    for i,s in enumerate(d['stems']):
        original=d['originals']['C3'][s];flip=d['cand']['C3_flip'][s]
        singles['A-original-flip'][s]=fuse([original,flip],.75,[1.,1.])
        singles['B-original-shift'][s]=fuse([original,shift[s]],.75,[1.,1.])
        singles['C-original-flip-shift'][s]=fuse([original,flip,shift[s]],.75,[1.,1.,1.])
        tr=trace(d,s,ss,job);strong[s]=tr['final'];fused[s]=tr['wbf'];rawinput[s]=sum([b[s] for _,b,_ in ssbase],[])
        if (i+1)%100==0:print('B FUSION',i+1,flush=True)
    for name,b in {**singles,'strong-three-C3-views':strong}.items():E.save_bank(a.out/(name+'.json.gz'),b)
    single=boot(d,singles,'A-original-flip');pool=boot(d,{'control-hflip':strong0,'three-C3-views':strong},'control-hflip')
    cov=coverage(d,rawinput,shift,{'control-hflip':strong0,'wbf':fused,'three-C3-views':strong},'control-hflip')
    base=pool['control-hflip']['metrics'];met=pool['three-C3-views']['metrics']
    # No undisclosed minimum gain invented. Nonzero novel coverage + both metrics positive is evidence only.
    passed=cov['0.9']['all']['novel']>0 and met['mAP50-95']>base['mAP50-95'] and met['AP90']>base['AP90']
    return dict(experiment='B-C3-shift44-20261211',single=single,strong_pool=pool,coverage=cov,decision='positive-research-only-no-production' if passed else 'stop',config=dict(shift=[4,4],canvas=[1024,1024],single_weights='equal',C3_total_weight=4.,C3_view_weights=[4/3]*3,head='unchanged frozen scene OOF'),limitations=['H600 only; no production authorization.','Coverage is GT-wise geometric existence, not AP or one-to-one recall.','Border stratum means GT touches the outer eight canvas pixels; all predictions remain in scoring, avoiding false-positive censoring.'])

def route(a,d):
    # No GT access in any selection rule. One target maximum per image, deterministic image hash ordering.
    from r9_cpu.util import same_class_iou
    P=d['P'];E=d['E'];ss,_=streams(d,True)
    base=E.unpack(P.read(ROOT/'runs/ops/flip-tta-20261211/h600/P13-hflip/predictions.json.gz'))
    info={Path(x['file_name']).stem:x for x in P.read(ROOT/'runs/data/mmd-r11-coco/val.json')['images']}
    import hashlib
    order=sorted(d['stems'],key=lambda s:hashlib.sha256(('20261211:'+s).encode()).hexdigest())
    high=[];low=[]
    for s in order:
        w,h=info[s]['width'],info[s]['height'];bank=sum([b[s] for n,b,_ in ss if n in ('C3','C4','R45Final','R45Best','ECDet','C3_flip','C4_flip','R45Final_flip','R45Best_flip','ECDet_flip')],[])
        if not bank:continue
        ious=same_class_iou(base[s],bank)
        choices={}
        for j,b in enumerate(base[s]):
            scale=max(b.xywh[2:])*1024
            if b.confidence<.05 or not 8<=scale<=192 or b.xywh[2]*w*b.xywh[3]*h>=96**2:continue
            q=ious[:,j];valid=[k for k,c in enumerate(bank) if c.category==b.category and c.confidence>=.1 and .50<=q[k]<=.98 and abs(c.xywh[0]-b.xywh[0])<=.3*b.xywh[2] and abs(c.xywh[1]-b.xywh[1])<=.3*b.xywh[3]]
            for label,lo,hi in [('high',.50,.85),('low',.90,.98)]:
                ks=[k for k in valid if lo<=q[k]<=hi]
                if not ks:continue
                k=max(ks,key=lambda k:bank[k].confidence);c=bank[k];x1,y1,x2,y2=np.minimum(b.xyxy,c.xyxy).copy();union=np.r_[np.minimum(b.xyxy[:2],c.xyxy[:2]),np.maximum(b.xyxy[2:],c.xyxy[2:])]*np.array([w,h,w,h])
                cx,cy=(union[:2]+union[2:])/2;side=max(128.,3*max(union[2:]-union[:2]));left=int(np.floor(cx-side/2));top=int(np.floor(cy-side/2));right=int(np.ceil(cx+side/2));bottom=int(np.ceil(cy+side/2))
                if left<0 or top<0 or right>w or bottom>h or side>min(w,h)*.8:continue
                record=dict(stem=s,slot=j,class_id=b.category,score=b.confidence,anchor=list(b.xywh),competitor=list(c.xywh),pair_iou=float(q[k]),group=label,crop=[left,top,right,bottom])
                rank=b.confidence*(1-float(q[k])) if label=='high' else b.confidence
                if label not in choices or rank>choices[label][0]:choices[label]=(rank,record)
        if 'high' in choices:high.append(choices['high'][1])
        if 'low' in choices:low.append(choices['low'][1])
    picked=high[:100];used={r['stem'] for r in picked}
    selected=picked+[r for r in low if r['stem'] not in used][:16]
    for i,r in enumerate(selected):r['id']=str(i)
    write(a.out/'route.json',selected)
    return dict(task='C-route',selected=len(selected),high=sum(r['group']=='high' for r in selected),low=sum(r['group']=='low' for r in selected),gt_used=False,thresholds=dict(anchor_min_score=.05,competitor_min_score=.1,canvas_max_side=[8,192],high_pair_iou=[.5,.85],low_pair_iou=[.9,.98],crop_context_multiple=3,crop_min_px=128,max_crop_fraction=.8),decision='ready')

def taskC(a,d):
    from e05_competition_eval import Box
    from r9_cpu.util import same_class_iou
    P=d['P'];E=d['E'];route=P.read(a.route);raw=E.unpack(P.read(a.candidates))
    base=E.unpack(P.read(ROOT/'runs/ops/flip-tta-20261211/h600/P13-hflip/predictions.json.gz'))
    arb={s:list(v) for s,v in base.items()};new={s:list(v) for s,v in base.items()};local={s:[] for s in d['stems']};rows=[];count={'attempted':len(route),'matched':0,'ambiguous':0,'neighbor_collision':0,'unmatched':0,'B_changed':0,'C_changed':0}
    for r in route:
        s=r['stem'];j=r['slot'];b=base[s][j];c=Box(b.category,tuple(r['competitor']),b.confidence);cands=raw[r['id']]
        # Local candidate floors are fixed; mutual target/competitor consistency and uniqueness, no GT.
        viable=[v for v in cands if v.category==b.category and v.confidence>=.05]
        if viable:
            q=same_class_iou([b,c],viable);rank=np.minimum(q[:,0],q[:,1]);ix=np.argsort(rank)[::-1];k=int(ix[0]);v=viable[k]
        if not viable or rank[k]<.5:count['unmatched']+=1;continue
        if len(ix)>1 and rank[k]-rank[int(ix[1])]<.10:count['ambiguous']+=1;continue
        others=[v0 for z,v0 in enumerate(base[s]) if z!=j and v0.category==b.category]
        if others and (same_class_iou(others,[v])>.3).any():count['neighbor_collision']+=1;continue
        count['matched']+=1;local[s].append(v)
        ib,ic=q[k];pick=c if ic>ib+.02 else b
        arb[s][j]=Box(b.category,pick.xywh,b.confidence);new[s][j]=Box(b.category,v.xywh,b.confidence)
        count['B_changed']+=pick is c;count['C_changed']+=1
        gt=d['truth'][s];gtq=same_class_iou(gt,[b])[0];gi=int(gtq.argmax()) if len(gt) else -1
        if gi>=0 and gtq[gi]>=.5:
            vals=same_class_iou([gt[gi]],[b,pick,v])[:,0]
            rows.append(dict(id=r['id'],stem=s,group=r['group'],gt=gi,IoU_A=float(vals[0]),IoU_B=float(vals[1]),IoU_C=float(vals[2]),third_vote_IoU_anchor=float(ib),third_vote_IoU_competitor=float(ic)))
    preds={'A-original':base,'B-arbitrate':arb,'C-local-coordinate':new}
    for name,p in preds.items():E.save_bank(a.out/(name+'.json.gz'),p)
    result=boot(d,preds,'A-original');ma=result['A-original']['metrics'];mb=result['B-arbitrate']['metrics'];mc=result['C-local-coordinate']['metrics']
    bpass=mb['mAP50-95']>ma['mAP50-95'] and mb['AP90']>ma['AP90'];cpass=mc['mAP50-95']>ma['mAP50-95'] and mc['AP90']>ma['AP90']
    group={}
    for g in ('high','low'):
        rs=[r for r in rows if r['group']==g];group[g]=dict(paired=len(rs),mean_delta_IoU_B=float(np.mean([r['IoU_B']-r['IoU_A'] for r in rs])) if rs else None,mean_delta_IoU_C=float(np.mean([r['IoU_C']-r['IoU_A'] for r in rs])) if rs else None,win_B=sum(r['IoU_B']>r['IoU_A'] for r in rs),win_C=sum(r['IoU_C']>r['IoU_A'] for r in rs))
    write(a.out/'target-pairs.json',rows)
    ss,_=streams(d,True)
    available={s:sum([bank[s] for _,bank,_ in ss],[])+base[s] for s in d['stems']}
    all_local={s:[] for s in d['stems']}
    for r in route:all_local[r['stem']]+=raw[r['id']]
    cov=coverage(d,available,all_local,preds,'A-original')
    return dict(experiment='C-sparse-Final60-20261211',counts=count,match_rate=count['matched']/len(route) if route else 0.,metrics=result,target_groups=group,coverage=cov,C_vs_B_mAP_pp=100*(mc['mAP50-95']-mb['mAP50-95']),C_vs_B_AP90_pp=100*(mc['AP90']-mb['AP90']),decision='research-arbitration' if bpass and not cpass else 'research-new-geometry' if cpass else 'stop',limitations=['GT is only used for posthoc paired IoU and scoring, never routing/matching.','Target IoU attribution keeps anchor GT identity; targets without IoU>=.50 GT match are excluded only from local IoU summaries, never AP.','All comparisons retain original scores, categories, order and per-image candidate count. No score recalibration or NMS rerun.','Low-disagreement control shares model/crop rule, but is observational, not a randomized causal route test.'])

def main(a):
    start=time.monotonic();cpu=time.process_time();d=load(a)
    result=taskB(a,d) if a.task=='B' else route(a,d) if a.task=='route' else taskC(a,d)
    result.update(wall_s=time.monotonic()-start,cpu_s=time.process_time()-cpu,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,exit_code=0,gpu_forwards_in_score=0,test_reads=0,head_fits=0)
    write(a.out/'results.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--views',type=Path,required=True);p.add_argument('--closeout',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--task',choices=['B','C','route'],required=True);p.add_argument('--candidates',type=Path);p.add_argument('--route',type=Path);main(p.parse_args())
