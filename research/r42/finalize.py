"""Saved-array attribution and compact receipt; no additional experiment."""
import os
import sys
from pathlib import Path

sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
if os.name!='nt':
    raise RuntimeError('Windows CPU only')
os.environ['CUDA_VISIBLE_DEVICES']='-1'

import argparse
import json
from collections import Counter
import numpy as np
import r15_score as P
from threadpoolctl import threadpool_limits
from research.r38_round8.increment import resource


def main(out):
    out.mkdir(parents=True,exist_ok=False)
    root=Path('runs/research/mmd-r42')
    source=root/'budget-01/evidence'
    report=P.read(source/'report.json')
    assert report['exit_code']==0
    assert P.sha(source/'stages.npz')==report['artifacts']['stages.npz']['sha256']
    with np.load(source/'stages.npz',allow_pickle=False) as z:st={k:z[k] for k in z.files}
    inc=Path('runs/research/mmd-r38-round8/increment-01/evidence')
    ir=P.read(inc/'report.json')
    assert P.sha(inc/'aligned_gt.npz')==ir['artifacts']['aligned_gt.npz']['sha256']
    with np.load(inc/'aligned_gt.npz',allow_pickle=False) as z:q={k:z[k] for k in z.files}
    results={}
    for ctx,base in [('withFull','V20'),('withoutFull','V16')]:
        results[ctx]={}
        pool=np.maximum(q['q__'+base+'_input'],q['q__Best_nms'])
        for t in (.75,.9,.95):
            mask=(pool<t)&(q['q__C3_nms']>=t)
            current=st[ctx+'__current__final100']>=t
            no=st[ctx+'__noC3__final100']>=t
            cases={}
            for case in report['protocol']['cases']:
                hit=st[ctx+'__'+case+'__final100']>=t
                cases[case]=dict(nms_unique_gt=int(mask.sum()),covered=int((mask&hit).sum()),
                    covered_also_without_C3=int((mask&hit&no).sum()),covered_not_without_C3=int((mask&hit&~no).sum()),
                    keeps_current_unique=int((mask&hit&current).sum()),loses_current_unique=int((mask&~hit&current).sum()),
                    new_vs_current_unique=int((mask&hit&~current).sum()))
            results[ctx][str(t)]=cases
    P.write(out/'retention_attribution.json',dict(results=results,source_report_sha256=P.sha(source/'report.json'),
        source_arrays_sha256=P.sha(source/'stages.npz'),source_sha256=P.sha(__file__),resource=resource(),exit_code=0,
        note='Same GT set can be covered by averaging even when C3 is absent. covered_not_without_C3 is a finite output contrast, not isolated C3 causal contribution. No new fusion/score/IoU/signals.'))
    raw=root/'receipt-01/receipt.json'
    receipt=json.loads(raw.read_text(encoding='utf-8-sig'))
    for attempt in receipt['attempts']:
        warning_counts=Counter()
        for w in attempt.pop('warning_types'):
            label='UserWarning: Zero area box skipped' if 'UserWarning: Zero area box skipped' in w['message'] else w['message']
            warning_counts[label]+=w['count']
        attempt['warning_counts']=warning_counts
    receipt['complete_receipt']=dict(path=str(raw),sha256=P.sha(raw),bytes=raw.stat().st_size)
    P.write(out/'receipt_summary.json',receipt)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    with threadpool_limits(limits=1):main(a.output)
