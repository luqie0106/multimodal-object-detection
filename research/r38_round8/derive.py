"""One summary of saved joint arrays; no IoU, fusion, AP or new experiments."""
import os
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
if os.name!='nt':raise RuntimeError('Windows CPU only')
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import argparse
import numpy as np
import r15_score as P
from research.r38_round8.increment import OLD,TS,resource
from research.r38_round8.joint import transitions


def main(out):
    out.mkdir(parents=True,exist_ok=False)
    source=Path('runs/research/mmd-r38-round8/joint-01/evidence')
    report=P.read(source/'report.json');assert report['exit_code']==0
    with np.load(source/'stages.npz',allow_pickle=False) as z:new={k:z[k] for k in z.files}
    with np.load(OLD/'aligned_gt.npz',allow_pickle=False) as z:old={k:z[k] for k in z.files}
    with np.load('runs/research/mmd-r38-round8/increment-01/evidence/aligned_gt.npz',allow_pickle=False) as z:q={k:z[k] for k in z.files}
    results={}
    for name,case in report['results'].items():
        base=case['recipe']['base'];parents=list(case['recipe']['additions'])
        actual=new[name+'__final100'];component={}
        for p in parents:
            component[p]=new['C3-'+base+'__final100'] if p=='C3' else old['stage__'+p+'-'+base+'__final100']
        union=np.maximum.reduce(list(component.values()))
        novelty={}
        for t in TS:
            codes=sum((q['q__'+p+'_nms']>=t).astype(int)*(1<<i) for i,p in enumerate(parents))
            novelty[str(t)]={str(code):dict(nms_new=int(((q['q__'+base+'_input']<t)&(codes==code)).sum()),
                final_retained=int(((q['q__'+base+'_input']<t)&(codes==code)&(actual>=t)).sum())) for code in range(1,1<<len(parents))}
        results[name]=dict(component_final_changes={p:transitions(v,actual) for p,v in component.items()},
            vs_component_final_union=transitions(union,actual),nms_novel_patterns=novelty,bit_order=parents,
            limitation='Components Best/Final use existing add4; joint Best2+Final2 changes dose. Component union is descriptive, not a deployable control or causal interaction.')
    P.write(out/'report.json',dict(cases=results,source_sha256=P.sha(source/'report.json'),
        arrays_sha256=P.sha(source/'stages.npz'),resource=resource(),exit_code=0))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();main(a.output)
