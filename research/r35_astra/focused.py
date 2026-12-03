"""Resolve whether wrong-class tails are actually higher-ranked than correct boxes.

Reads only frozen final predictions and the completed census, without WBF,
new AP variants, head fitting, images or detector calls.
"""
import run as C
from collections import Counter
import time


def main():
    started=time.monotonic()
    C.PROC.nice(C.psutil.BELOW_NORMAL_PRIORITY_CLASS)
    out=C.Path('runs/research/mmd-r35-astra/focused-01')
    out.mkdir(parents=True,exist_ok=False)
    with C.threadpool_limits(limits=2):
        d=C.R.load(members=False)
        pins={}
        def check(p,h): pins[str(p)]=C.M.require_hash(p,h)
        rows,rec=C.S.load_reference(C.M,check,'V16',d['stems'])
        primary=C.Path('runs/research/mmd-r35-astra/census-01/evidence')
        execution=C.R.read(primary/'execution.json')
        for n,h in execution['output_hashes'].items(): check(primary/n,h)
        objects=C.R.read(primary/'objects.json.gz')
        result={'thresholds':{}}
        for t in C.TS:
            stats=Counter(); ratios=[]; cases=[]; per_class={c:Counter() for c in C.M.CLASSES}
            for s in d['stems']:
                gt=d['truth'][s]; final=rows[s]
                mm,same,other=C.matrix(final,gt)
                cc,_,_=C.arr(gt); pc,_,score=C.arr(final)
                assignment=C.greedy(same,t)
                tp_for_gt={int(g):j for j,g in enumerate(assignment) if g>=0}
                for j,b in enumerate(final):
                    if assignment[j]>=0: continue
                    sq=float(same[j].max()) if len(gt) else 0.
                    oq=float(other[j].max()) if len(gt) else 0.
                    if sq<t and oq>=t:
                        g=int(other[j].argmax())
                        correct=C.np.flatnonzero(same[:,g]>=t)
                        stats['wrong_class_rows']+=1
                        if len(correct):
                            best=int(correct[0]); ratio=float(score[j]/score[best]); ratios.append(ratio)
                            label='wrong_ahead_of_best_correct' if j<best else 'wrong_behind_best_correct'
                            stats[label]+=1
                            if j<20: stats['top20_'+label]+=1
                            per_class[C.M.CLASSES[b.category]][label]+=1
                        else:
                            stats['wrong_with_no_correct_final']+=1
                            if j<20: stats['top20_wrong_with_no_correct_final']+=1
                            if len(cases)<20: cases.append(dict(stem=s,rank=j,pred=C.M.CLASSES[b.category],gt=C.M.CLASSES[cc[g]],score=float(score[j]),iou=oq))
                for g,j in tp_for_gt.items():
                    # Same object/class has a higher-scored >=.5 but below-t row.
                    higher=(same[:j,g]>=.5)&(same[:j,g]<t)
                    if higher.any():
                        stats['TP_with_higher_same_object_loose_localization']+=1
                        stats['higher_loose_rows']+=int(sum(higher))
                stats['one_to_one_TP']+=len(tp_for_gt)
            result['thresholds'][str(t)]={'counts':dict(stats),'wrong_correct_score_ratio_quantiles':C.np.quantile(ratios,[0,.25,.5,.75,.9,.99,1]).tolist(),
                'per_predicted_class':{k:dict(v) for k,v in per_class.items()},'no_correct_examples':cases}
        # Count geometry supplied only by modality-bearing groups, without claiming causality.
        groups={'RGBDT':['YOLO_RGBDT'],'RGBIR':['R6_RGBIR','R7_RGBIR'],
                'RGB':['YOLO_RGB','RT_RGB','DEIM_RGB','RF_RGB','W_RGB','X_RGB']}
        result['modality_groups']={}
        for t in C.TS:
            masks={k:C.np.array([max(o['families'][n] for n in ns)>=t for o in objects]) for k,ns in groups.items()}
            result['modality_groups'][str(t)]={k:{'hits':int(sum(v)),
                'unique_vs_other_groups':int(sum(v & ~C.np.logical_or.reduce([z for n,z in masks.items() if n!=k])))} for k,v in masks.items()}
        result['classes']={c:{'gt':v['gt'],'input':v['coverage']['input'],'final':v['coverage']['final100'],
            'AP':rec['metrics']['per_class'][c]['AP50-95'],'AP90':rec['metrics']['per_class'][c]['by_iou']['0.90']}
            for c,v in C.R.read(primary/'summary.json')['slices']['class'].items()}
        result['common_miss50']=[{k:o[k] for k in ('stem','j','class','size','q','wrong')} for o in objects if o['q']['input']<.5]
        C.guard()
        result['execution']={'seconds':time.monotonic()-started,'priority':str(C.PROC.nice()),
            'peak_working_set':C.PROC.memory_info().peak_wset,'threads':C.threadpool_info(),
            'torch_imported':'torch' in C.sys.modules,'cuda_visible':C.os.environ['CUDA_VISIBLE_DEVICES'],
            'source_sha256':C.P.sha(__file__),'helper_sha256':C.P.sha(C.__file__),'verified_sha256':pins,'exit_code':0}
        C.R.save(out/'focused.json',result)


if __name__=='__main__': main()
