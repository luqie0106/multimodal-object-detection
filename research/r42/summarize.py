"""Close the audit using saved row tables only; no IoU/fusion/AP recomputation."""
import os
import sys
from pathlib import Path

sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
if os.name!='nt':
    raise RuntimeError('Windows CPU only')
os.environ['CUDA_VISIBLE_DEVICES']='-1'

import argparse
from collections import Counter
import gzip
import json
import time
import numpy as np
import r15_score as P
from threadpoolctl import threadpool_limits
from research.r42.audit import changes, candidate_summary, resource


def describe(rows):
    return dict(rows=len(rows),scenes=len({r['scene'] for r in rows}),images=len({r['stem'] for r in rows}),
        high_score=sum(r['score']>=.3 for r in rows),two_witnesses=sum(r['support']>=2 for r in rows),
        both=sum(r['score']>=.3 and r['support']>=2 for r in rows),
        x_agree_ge90=sum(r['x_agree']>=.9 for r in rows),
        sizes=dict(Counter('small' if r['area']<1024 else 'medium' if r['area']<9216 else 'large' for r in rows)),
        slices=dict(Counter(r['scene_slice'] for r in rows)))


def relative(rows, source):
    rr=[r for r in rows if source+'_q' in r and max(r['q'],r[source+'_q'])>=.5]
    if not rr:
        return dict(n=0)
    a=np.array([r[source+'_q'] for r in rr]); b=np.array([r['q'] for r in rr])
    return dict(n=len(rr),mean_c3_minus_source=float((b-a).mean()),better_001=int((b>a+.01).sum()),
        worse_001=int((b<a-.01).sum()),changes=changes(a,b),
        note='Same real cluster and same fused-bound GT; confidence-selected members, not GT-best candidates. Different rows can share a GT.')


def main(source,out):
    start=time.monotonic()
    out.mkdir(parents=True,exist_ok=False)
    report=P.read(source/'report.json')
    assert report['exit_code']==0
    tables={k:[] for k in ('candidates','clusters')}
    for shard in range(4):
        for name in tables:
            path=source/f'shard-{shard}/{name}.jsonl.gz'
            key=str(path.relative_to(source)).replace('\\','/')
            artifacts={k.replace('\\','/'):v for k,v in report['artifacts'].items()}
            assert P.sha(path)==artifacts[key]['sha256']
            with gzip.open(path,'rt',encoding='utf-8') as f:
                tables[name].extend(json.loads(line) for line in f)
    results={}
    for case,result in report['results'].items():
        base=result['interpretation']
        base_key='V16' if case.endswith('V16') else 'V20'
        cr=[r for r in tables['clusters'] if r['case']==case]
        candidates=tables['candidates']
        novelty={}
        for threshold,item in result['c3_novelty'].items():
            t=float(threshold)
            ids={(r['stem'],r['j']) for r in item['ids']}
            nr=[r for r in candidates if (r['stem'],r['gt']) in ids and r['q']>=t]
            present={(r['stem'],r['gt']) for r in nr}
            protected=[r for r in cr if (r['stem'],r['gt']) in ids and r['q']>=t]
            novelty[threshold]=dict(nms_unique_gt=len(ids),in_saved_candidate_rows=len(present),
                missing_from_gt_best_candidate_rows=len(ids-present),observable=describe(nr),
                current_final_retained=item['stages']['final100'],
                saved_target_bound_clusters=len(protected),
                target_bound_clusters_final_selected=sum(r['final'] for r in protected),
                c3_hit_fused_miss=sum(r['fused_q']<t for r in protected),
                relative_witness_margin_ge005=sum(r['support_margin']>=.05 for r in protected),
                full_coordinate_condition=sum(r['support_margin']>=.05 and r['support']>=2 and r['score']>=.3 for r in protected))
        reliable=[r for r in candidates if r['score']>=.3 and r['support']>=2]
        condition=[r for r in cr if r['score']>=.3 and r['support']>=2 and r['support_margin']>=.05]
        pairs={p:{'all':relative(cr,p),'high_score':relative([r for r in cr if r['score']>=.3],p)} for p in ('XFinal','Full')}
        results[case]=dict(interpretation=base,unique_observables=novelty,
            high_score_two_witnesses=candidate_summary(reliable,base_key),
            coordinate_condition_all_saved=dict(rows=len(condition),fused_matched=sum(r['fused_q']>=.5 for r in condition),
                c3_matched=sum(r['q']>=.5 for r in condition),final_selected=sum(r['final'] for r in condition)),
            c3_vs_family=pairs)
    compact={k:v for k,v in report.items() if k not in ('results','worker_receipts','artifacts','old_assets','input_verification')}
    compact['results']={}
    for case,r in report['results'].items():
        copied=dict(r)
        copied['c3_novelty']={t:{k:v for k,v in n.items() if k!='ids'} for t,n in r['c3_novelty'].items()}
        compact['results'][case]=copied
    compact['worker_resources']=[{k:v for k,v in r.items() if k!='stems'} for r in report['worker_receipts']]
    compact['complete_report_sha256']=P.sha(source/'report.json')
    compact['complete_report_path']=str(source/'report.json')
    P.write(out/'audit_summary.json',compact)
    P.write(out/'derived.json',dict(results=results,source_report_sha256=P.sha(source/'report.json'),
        source_sha256=P.sha(__file__),seconds=time.monotonic()-start,resource=resource(),exit_code=0,
        note='Post-audit descriptive summaries of saved rows only. No new signals, thresholds, scores or interventions.'))
    manifest={str(p.relative_to(out)):dict(bytes=p.stat().st_size,sha256=P.sha(p)) for p in out.iterdir()}
    P.write(out/'manifest.json',manifest)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--source',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    with threadpool_limits(limits=1):
        main(a.source,a.output)
