"""Summarize completed R44 evidence without refitting, refusion or rescoring."""
import argparse
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
import r15_score as P


def main(source,out):
    out.mkdir(parents=True,exist_ok=False)
    report=P.read(source/'report.json');assert report['exit_code']==0
    assert int((source.parent/'logs/exit_code.txt').read_text())==0
    assert report['baseline_exact_images']==600 and report['head_fits']==15
    prior=P.read('runs/research/mmd-r43/analysis-01/evidence/report.json')['results']['CB-V16-C4']
    extras={}
    with np.load(source/'coverage.npz',allow_pickle=False) as z:
        for name,r in report['results'].items():
            assert P.sha(source/(name+'.json.gz'))==r['prediction_sha256']
            cls=r['per_class_delta_pp'];top20={}
            for t,bands in r['errors'].items():
                after=bands['top20'];before=prior['errors'][t]['top20']
                top20[t]={k:after.get(k,0)-before.get(k,0) for k in set(after)|set(before)}
            extras[name]=dict(classes_positive=sum(v>0 for v in cls.values()),classes_negative=sum(v<0 for v in cls.values()),
                leave_one_named_rare_out_pp={c:sum(v for k,v in cls.items() if k!=c)/(len(cls)-1) for c in ('ball','light','garbage can','uav','tricycle')},
                top20_error_delta=top20,coverage_counts={str(t):int((z[name]>=t).sum()) for t in (.5,.75,.9,.95)})
    for rec in report['model_records']:assert P.sha(rec['path'])==rec['sha256']
    # Production integrity only: no Test prediction parsing or evaluation.
    delivery=P.read('runs/ops/r43-production/mac-delivery-receipt.json')
    production=P.read('runs/ops/r43-production/delivery/complete.json');preserved={}
    for v,r in production['versions'].items():
        for name,key in (('results.zip','results_sha256'),('project_version.zip','project_sha256')):
            path=Path('runs/ops/r43-production/delivery')/v/name
            assert P.sha(path)==r[key];preserved[str(path)]=r[key]
    stderr=(source.parent/'logs/stderr.log').read_text(errors='replace')
    errors=[s for s in stderr.splitlines() if any(x in s for x in ('Traceback','Error:','Exception:'))]
    assert not errors
    P.write(out/'analysis.json',report)
    P.write(out/'derived.json',dict(cases=extras,method='Saved metrics and coverage arrays only',exit_code=0))
    P.write(out/'receipt.json',dict(source_report_sha256=P.sha(source/'report.json'),pool_receipt=P.read(source/'pool_receipt.json'),
        contract_checks=P.read(source/'contract_checks.json'),preserved=preserved,mac_delivery_sha256=P.sha('runs/ops/r43-production/mac-delivery-receipt.json'),
        logs={p.name:dict(bytes=p.stat().st_size,sha256=P.sha(p)) for p in (source.parent/'logs').glob('*') if p.is_file()},
        warnings=sum('Warning:' in line for line in stderr.splitlines()),error_lines=errors,exit_code=0,completed_unix=time.time()))
    P.write(out/'manifest.json',{p.name:dict(bytes=p.stat().st_size,sha256=P.sha(p)) for p in out.glob('*.json')})
    print(out/'receipt.json',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();main(a.source,a.output)
